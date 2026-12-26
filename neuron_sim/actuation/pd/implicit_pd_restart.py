"""Host snapshots of persistent implicit PD controls, in output-slot order."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.actuation.pd.implicit_pd_step.static import HISTORY, fields
from neuron_sim.types import Data, DisableBit, Model

OPERATOR = Operator(
    name="implicit_pd_restart",
    summary="Host snapshots and restores of persistent implicit PD controls.",
    reference=(),
    kernel=(),
    static=("STATE", "Snapshot", "save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

STATE = ("pd_target_length", "pd_target_velocity", "pd_target_xquat", "pd_kp", "pd_kd",
         "pd_selected", "pd_enabled", *HISTORY)


@dataclass(frozen=True)
class Snapshot:
    channels: tuple
    nenv: int
    state: Mapping[str, np.ndarray]


def _channels(model):
    keys = ("actuator_outadr", "actuator_outnum", "actuator_ctrladr", "actuator_ctrlnum",
            "actuator_ctrllimited", "actuator_ctrlrange", "actuator_dyntype", "actuator_dynprm",
            "actuator_trntype", "actuator_trnid", "actuator_gear", "actuator_cranklength", "actuator_group",
            "actuator_forcelimited", "actuator_forcerange", "actuator_gaintype", "actuator_gainprm",
            "actuator_biastype", "actuator_biasprm", "jnt_type", "jnt_dofadr", "jnt_actfrclimited",
            "jnt_actfrcrange", "pd_orientation", "pd_speed", "pd_drive", "pd_brake")
    tables = tuple((key, value.dtype.str, value.shape, value.tobytes())
                   for key in keys if (value := model.arrays.get(key)) is not None)
    names = model.arrays.get("names", np.empty(0, np.uint8)).tobytes()
    labels = tuple(tuple(names[offset:names.index(b'\0', offset)] for offset in model.arrays.get(key, ()))
                   for key in ("name_actuatoradr", "name_jntadr", "name_tendonadr", "name_siteadr", "name_bodyadr"))
    return (model.nout, model.nv, model.dtype, model.opt.timestep, model.opt.disableactuator,
            model.opt.disableflags & DisableBit.ACTUATION, labels, tables)


def _validate(ports, state, nenv):
    if set(state) != set(STATE):
        raise ValueError("invalid implicit PD state fields")
    for name, value in state.items():
        shape, dtype = ports[name]
        if not isinstance(value, np.ndarray) or value.shape != (nenv, *shape) or value.dtype != dtype:
            raise ValueError(f"invalid shape or dtype for {name}")


def _controls(ports, data):
    state = {name: getattr(data, name, None) for name in STATE}
    _validate(ports, state, data.nenv)
    return state


def save(model: Model, data: Data) -> Snapshot:
    """Capture all rows without retaining Data, model caches or derived loads."""
    model = model.cast(data.dtype)
    state = _controls(fields(model), data)
    frozen = {name: np.frombuffer(value.tobytes(), value.dtype).reshape(value.shape)
              for name, value in state.items()}
    return Snapshot(_channels(model), data.nenv, MappingProxyType(frozen))


def _ids(values, count):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("expected one-dimensional integer environment IDs")
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError("boolean environment ID")
    if np.any(ids < 0) or np.any(ids >= count):
        raise IndexError("environment ID outside batch")
    return ids.astype(np.intp, copy=False)


def restore(model: Model, data: Data, snapshot: Snapshot, env_ids=None, *, src_ids=None) -> Data:
    """Restore matching rows or map src_ids to distinct env_ids, without changing inputs.

    Non-control fields remain shared with data. Supply current transmission, mass
    response and held loads before running implicit_pd_step on the result.
    """
    model = model.cast(data.dtype)
    if snapshot.channels != _channels(model):
        raise ValueError("incompatible implicit PD channels")
    ports = fields(model)
    _validate(ports, snapshot.state, snapshot.nenv)
    state = _controls(ports, data)
    if env_ids is None and src_ids is None and data.nenv != snapshot.nenv:
        raise ValueError("full restore requires equal batch sizes")
    dst = np.arange(data.nenv) if env_ids is None else _ids(env_ids, data.nenv)
    src = _ids(dst if src_ids is None else src_ids, snapshot.nenv)
    if src.size != dst.size or np.unique(dst).size != dst.size:
        raise ValueError("each source requires a distinct destination")
    restored = {name: value.copy() for name, value in state.items()}
    for name, value in restored.items():
        value[dst] = snapshot.state[name][src]
    return data.replace(**restored)
