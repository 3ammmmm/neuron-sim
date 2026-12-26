"""Snapshot USD joint identities and the current assembled limit rows."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout_constraint import _sparse
from neuron_sim.io.usd_physics.usd_six_axis_joint import AXES
from neuron_sim.ops.operator import Operator
from neuron_sim.types import ConstraintType, JointType

OPERATOR = Operator(
    name="usd_limit_provenance",
    summary="Map active joint-limit constraint rows to the USD joint and limit side that own them.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdJoint", "LimitSource", "UsdLimitProvenance", "usd_limit_provenance"),
    device_entry=None,
    status="reference",
    internal=False,
)


class UsdJoint(NamedTuple):
    name: str
    joint_id: int
    jnt_qposadr: int
    jnt_dofadr: int
    limited: bool


class LimitSource(NamedTuple):
    name: str
    side: str


@dataclass(frozen=True)
class UsdLimitProvenance:
    by_path: Mapping[str, tuple[UsdJoint, ...]]
    by_name: Mapping[str, UsdJoint]
    by_id: Mapping[int, UsdJoint]
    by_row: Mapping[int, LimitSource]
    row_for: Mapping[LimitSource, int]


def _joints(model):
    names = bytes(model.names)
    paths = defaultdict(list)
    joints = {}
    for joint_id, start in enumerate(model.name_jntadr):
        name = names[start:names.index(b'\0', start)].decode()
        path, _, axis = name.partition(':')
        kind = model.jnt_type[joint_id]
        limited = bool(model.jnt_limited[joint_id])
        if kind == JointType.FREE:
            valid = name == path and not limited
        else:
            valid = axis in AXES and kind == (JointType.SLIDE if axis.startswith('trans') else JointType.HINGE)
        if not valid or not path.startswith('/') or name in joints:
            raise ValueError(f'invalid or ambiguous USD joint: {name}')
        joint = UsdJoint(name, joint_id, int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id]), limited)
        paths[path].append(joint)
        joints[name] = joint
    return {path: tuple(group) for path, group in paths.items()}, joints


def usd_limit_provenance(model, data, *, env=0):
    """Read one assembled environment of load_usd, or compile_usd with C MjData.

    by_path groups surviving axes; free bodies use their own absolute path.
    row_for[(full_name, 'lower' or 'upper')] exists only while active. Row
    numbers refer to this input's storage, not to a persistent identity.
    """
    paths, joints = _joints(model)
    owners = {joint.joint_id: joint for joint in joints.values()}
    if data.efc_type.ndim == 2:
        if not 0 <= env < data.nenv:
            raise ValueError('invalid environment')
        types, ids = data.efc_type[env], data.efc_id[env]
        active = data.efc_active[env]
        jac = data.efc_J[env]
    else:
        if env != 0:
            raise ValueError('C data has only environment zero')
        types, ids = data.efc_type[:data.nefc], data.efc_id[:data.nefc]
        active = True
        jac = None if _sparse(model) else data.efc_J.reshape(data.nefc, model.nv)

    rows, inverse = {}, {}
    for row in np.flatnonzero(active & (types == ConstraintType.LIMIT_JOINT)):
        joint = owners.get(int(ids[row]))
        if joint is None or not joint.limited:
            raise ValueError(f'invalid limit owner at row {row}')
        if jac is None:
            start = data.efc_J_rowadr[row]
            if data.efc_J_rownnz[row] != 1 or data.efc_J_colind[start] != joint.jnt_dofadr:
                raise ValueError(f'invalid sparse limit Jacobian at row {row}')
            direction = data.efc_J[start]
        else:
            direction = jac[row, joint.jnt_dofadr]
        if abs(direction) != 1:
            raise ValueError(f'invalid limit direction at row {row}')
        source = LimitSource(joint.name, 'lower' if direction > 0 else 'upper')
        if source in inverse:
            raise ValueError(f'duplicate limit source: {source}')
        rows[int(row)] = source
        inverse[source] = int(row)
    return UsdLimitProvenance(*(MappingProxyType(table) for table in (paths, joints, owners, rows, inverse)))
