"""Independent MuJoCo trajectories for indexed reset and Euler restart."""

from dataclasses import dataclass

import mujoco
import numpy as np

XML = """
<mujoco>
  <option timestep="0.00390625" gravity="0 0 0" solver="CG" jacobian="dense">
    <flag island="disable"/>
  </option>
  <default>
    <joint type="slide" solreflimit="0.125 1" solimplimit="0.5 0.5 0.001"/>
    <geom size="0.125" mass="1" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body><joint name="drive" ref="0.25"/><geom/></body>
    <body><joint range="-0.5 0.5"/><geom/></body>
    <body><joint range="-0.5 0.5"/><geom/></body>
  </worldbody>
  <actuator><general joint="drive" dyntype="filter" dynprm="0.03125"/></actuator>
</mujoco>
"""
STATE = ('qpos', 'qvel', 'act', 'qacc_warmstart', 'time')
FIELDS = (*STATE, 'ctrl', 'efc_active', 'efc_type', 'efc_id')


@dataclass(frozen=True)
class Frame:
    action: str
    inputs: dict
    expected: dict


def _snapshot(model, rows):
    fields = {name: np.stack([getattr(row, name) for row in rows]) for name in (*STATE, 'ctrl')}
    limited = np.flatnonzero(model.jnt_limited).tolist()
    shape = (len(rows), 2 * len(limited))
    active = fields['efc_active'] = np.zeros(shape, bool)
    for name in ('efc_type', 'efc_id'):
        fields[name] = np.zeros(shape, np.int32)
    for env, row in enumerate(rows):
        assert not row.warning.number.any(), env
        jacobian = row.efc_J.reshape(row.nefc, model.nv)
        for index in range(row.nefc):
            assert row.efc_type[index] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
            joint = row.efc_id[index]
            sign = jacobian[index, model.jnt_dofadr[joint]]
            assert sign in (-1, 1)
            slot = 2 * limited.index(joint) + int(sign < 0)
            assert not active[env, slot]
            active[env, slot] = True
            fields['efc_type'][env, slot] = row.efc_type[index]
            fields['efc_id'][env, slot] = joint
    return fields


def _pose(ids, cycle, dtype):
    offset = ids + cycle
    qpos = np.zeros((len(ids), 3), dtype)
    qpos[:, 0] = 0.25 + offset / 512
    joint = 1 + offset % 2
    side = np.where(offset % 4 < 2, -1, 1)
    leaving = offset % 5 == 0
    qpos[np.arange(len(ids)), joint] = side * np.where(leaving, 0.5 + 1 / 512, 0.625)
    qvel = np.zeros_like(qpos)
    qvel[:, 0] = (offset + 1) / 256
    qvel[np.arange(len(ids)), joint] = np.where(leaving, -side, 0)
    return dict(qpos=qpos, qvel=qvel)


def index_reset_sequence(nenv, selections, dtype, *, default_reset=False):
    """Yield public calls and detached post-call states in physical environment order."""
    model = mujoco.MjModel.from_xml_string(XML)
    rows = [mujoco.MjData(model) for _ in range(nenv)]
    envs = np.arange(nenv)
    for cycle, selection in enumerate((envs, *selections)):
        ids = np.asarray(selection, dtype=np.intp)
        pose = {} if cycle and default_reset else _pose(ids, cycle, dtype)
        for index, env in enumerate(ids):
            fresh = mujoco.MjData(model)
            for name, values in pose.items():
                getattr(fresh, name)[:] = values[index]
            rows[env] = fresh
        yield Frame('reset', dict(env_ids=ids, **pose), _snapshot(model, rows))
        for step in range(2):
            ctrl = ((envs[:, None] + 16 + 3 * cycle + step) / 128).astype(dtype)
            for row, command in zip(rows, ctrl, strict=True):
                row.ctrl[:] = command
                mujoco.mj_step(model, row)
            yield Frame('step', dict(ctrl=ctrl), _snapshot(model, rows))
