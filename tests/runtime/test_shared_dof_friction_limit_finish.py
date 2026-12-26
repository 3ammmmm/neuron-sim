"""Compare shared-DOF friction and limit rows with independently keyed MuJoCo rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment

SEGMENT = 'constraint_assemble'
FIELDS = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')
FRICTION = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
LIMIT = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
LOWER, INSIDE, UPPER = -1.0625, .25, 1.03125
pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def make_model(swapped=False):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option jacobian="dense"/><worldbody>
      <body><joint type="slide" frictionloss=".125" solreffriction="-10 -4"/>
        <inertial pos="0 0 0" mass="3" diaginertia="1 1 1"/></body>
      <body><joint type="slide" limited="true" range="-1 1" margin=".0625" frictionloss=".375"
        solreffriction="-32 -8" solimpfriction=".3 .5 .25"
        solreflimit="-256 -24" solimplimit=".7 .9 .25"/>
        <inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body>
    </worldbody></mujoco>''')
    if swapped:
        for friction, limit in ((mjm.dof_solref, mjm.jnt_solref), (mjm.dof_solimp, mjm.jnt_solimp)):
            friction[1], limit[1] = limit[1].copy(), friction[1].copy()
    return mjm


def check_rows(result, env, state, position, dtype):
    lower, upper = position == LOWER, position == UPPER
    active = [True, True, lower, upper]
    np.testing.assert_array_equal(result.efc_active[env], active)
    np.testing.assert_array_equal(result.efc_type[env], [FRICTION, FRICTION, LIMIT, LIMIT])
    np.testing.assert_array_equal(result.efc_id[env], [0, 1, 1, 1])

    rows = {(kind, obj): row for row, (kind, obj) in enumerate(zip(state.efc_type, state.efc_id, strict=True))}
    keys = [(FRICTION, 0), (FRICTION, 1)]
    if lower or upper:
        keys.append((LIMIT, 1))
    assert state.nefc == len(keys) and rows.keys() == set(keys)
    indices = [rows[key] for key in keys]
    reference = {name: getattr(state, name)[indices] for name in FIELDS if name != 'efc_J'}
    reference['efc_J'] = state.efc_J.reshape(state.nefc, 2)[indices]
    actual = {name: getattr(result, name)[env, active] for name in FIELDS}
    testing.assert_fields(actual, reference, SEGMENT, dtype=dtype)
    inactive = np.logical_not(active)
    cleared = {name: getattr(result, name)[env, inactive] for name in ('efc_J', 'efc_aref')}
    zeros = {name: np.zeros_like(value) for name, value in cleared.items()}
    testing.assert_fields(cleared, zeros, SEGMENT, dtype=dtype)
    return reference


def replay(dtype, frames, swapped=False):
    mjm = make_model(swapped)
    model = loader.put_model(mjm).cast(dtype)
    result = None
    for frame, positions in enumerate(frames):
        sources = []
        for env, position in enumerate(positions):
            state = mujoco.MjData(mjm)
            state.qpos[:] = (.125, position)
            state.qvel[:] = (-.75, (.5 + env * .25) * (-1)**frame)
            sources.append(state)
        prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM', 'mj_collision')
        assert all(state.ncon == state.nefc == 0 for state in prepared)
        data = loader.put_data(mjm, prepared, model, dtype)
        if result is None:
            assert not data.efc_active.any()
        else:
            data = result.replace(qpos=data.qpos, qvel=data.qvel)
        result = run_segment(model, data, SEGMENT, device='reference')
        solved = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
        references = [check_rows(result, env, state, positions[env], dtype) for env, state in enumerate(solved)]
    return references


@pytest.mark.parametrize('position', [LOWER, INSIDE, UPPER], ids=['lower', 'inside', 'upper'])
def test_shared_dof(dtype, position):
    replay(dtype, [(position,)])


def test_reassemble_mixed_batch(dtype):
    replay(dtype, [(LOWER, INSIDE, UPPER), (INSIDE, UPPER, LOWER), (UPPER, LOWER, INSIDE)])


def test_swap_family_parameters(dtype):
    frames = [(LOWER, UPPER)]
    baseline = replay(dtype, frames)
    swapped = replay(dtype, frames, swapped=True)
    for before, after in zip(baseline, swapped, strict=True):
        for name in ('efc_D', 'efc_aref'):
            assert before[name][0] == after[name][0]
            assert np.all(before[name][1:] != after[name][1:])
