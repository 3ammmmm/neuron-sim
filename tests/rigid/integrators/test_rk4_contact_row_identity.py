"""Recover RK4 row owners after depth compaction, including equal-time stages."""

from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4

BODIES = ''.join(f'''<body pos="{offset} 0 0"><freejoint/>
    <inertial pos="0 0 0" mass="1" diaginertia=".125 .125 .125"/>
    <geom type="sphere" pos=".03125 0 0" size=".125" conaffinity="0"/>
  </body>''' for offset in (-1, 0, 1))
XML = f'''<mujoco>
  <custom><numeric name="max_contact_points" data="2"/></custom>
  <option integrator="RK4" timestep=".015625" gravity="0 0 -8" solver="Newton" jacobian="dense">
    <flag warmstart="disable" island="disable"/>
  </option>
  <default><geom condim="1" solref=".25 1" solimp=".5 .5 .01"/></default>
  <worldbody><geom type="plane" size="3 3 .1"/>{BODIES}</worldbody>
</mujoco>'''
PATHS = {
    'swap': ((-32, -16, 128), (.2578125, 0, 0)),
    'replace': ((-8, -24, 4), (.25, 0, -.25)),
    'alternate': ((-8, 4, 128), (.25, -.25, 0)),
    'return': ((-1, 128, 128), (.0625, 0, 0)),
    'move': ((-48, -16, 128), (0, 0, 0)),
    'empty': ((128, 128, 128), (0, 0, 0)),
    'tie': ((-16, -16, 128), (0, 0, 0)),
}
GRID = tuple(product(range(-19, 21, 2), np.linspace(-np.pi, np.pi, 21, endpoint=False)))


def _sources(mjm, dtype, case):
    rng = np.random.default_rng(1184)
    for gap, angle in GRID if case == 'grid' else [(0, 0)]:
        state = mujoco.MjData(mjm)
        poses = state.qpos.reshape(3, 7)
        speeds = state.qvel.reshape(3, 6)
        if case == 'grid':
            gaps, vertical = (gap, -24, 128), (-.25, .125, 0)
            poses[0, 3:] = np.cos(angle / 2), 0, np.sin(angle / 2), 0
            quats = rng.normal(size=(2, 4))
            poses[1:, 3:] = quats / np.linalg.norm(quats, axis=1, keepdims=True)
            speeds[:, 5] = .25
        else:
            gaps, vertical = PATHS[case]
        if case == 'move':
            speeds[:, 0] = .25
        speeds[:, 2] = vertical
        mujoco.mj_kinematics(mjm, state)
        height = np.sum(state.xmat[1:, 6:] * mjm.geom_pos[1:], axis=1)
        poses[:, 2] = mjm.geom_size[1:, 0] + np.asarray(gaps) / 8192 - height
        state.qpos[:] = state.qpos.astype(dtype)
        state.qvel[:] = state.qvel.astype(dtype)
        yield state


def _check_input(mjm, start, previous, frame, fraction):
    interval = fraction * mjm.opt.timestep
    positions = start['qpos'].astype(np.float64)
    for env, position in enumerate(positions):
        rates = previous['qvel'][env].astype(np.float64)
        for body, velocity in enumerate(rates.reshape(3, 6)):
            quat = slice(7 * body + 3, 7 * body + 7)
            jacobian = np.empty((3, 3))
            mujoco.mjd_subQuat(previous['qpos'][env, quat], position[quat], jacobian, None)
            velocity[3:] = jacobian @ velocity[3:]
        mujoco.mj_integratePos(mjm, position, rates, interval)
    expected = dict(qpos=positions, time=start['time'] + interval,
                    qvel=start['qvel'] + interval * previous['qacc'].astype(np.float64))
    testing.assert_fields(frame, expected, 'integrate_rk4', dtype=frame['qpos'].dtype)


def _check_mass_solve(mjm, state, force, actual):
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, state, mass)
    condition = np.linalg.cond(mass, np.inf)
    assert condition <= 64
    rhs = state.qfrc_smooth + force
    bound = 16 * np.finfo(np.float32).eps
    residual = np.abs(mass @ actual - rhs) / (np.abs(mass) @ np.abs(actual) + np.abs(rhs) + 1)
    forward = np.abs(actual - state.qacc) / (np.abs(state.qacc) + 1)
    assert residual.max() <= bound and forward.max() <= condition * bound
    return condition, residual.max() / bound, forward.max() / (condition * bound)


def _check_stage(mjm, frame, rules):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    dtype = frame['qpos'].dtype
    contacts, replay, rows, solves = [], [], [], []
    forces = np.zeros(frame['efc_force'].shape)
    generalized = np.zeros(frame['qvel'].shape)
    acceleration = np.empty_like(generalized)
    state = mujoco.MjData(mjm)
    for env, position in enumerate(frame['qpos']):
        mujoco.mj_resetData(mjm, state)
        state.qpos[:] = position
        state.qvel[:] = frame['qvel'][env]
        state.time = frame['time'][env]
        mujoco.mj_forward(mjm, state)
        assert not state.warning.number.any()
        contacts.append(mjref.contacts(mjm, state))
        rows.append(mjref.efc(mjm, state))
        generalized[env] = state.efc_J.reshape(-1, mjm.nv).T @ state.efc_force
        if dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), contacts[-1]))
            solves.append(_check_mass_solve(mjm, state, generalized[env], frame['qacc'][env]))
        acceleration[env] = state.qacc
    match = metrics.match_contacts(mjm, contacts, frame, 'contact_assemble', rules, dtype.name, dtype,
                                     params=True, pointwise=dtype == np.float64, replay=replay or None)
    for result in match.results:
        assert result.ok, result.line()
    assert not frame['overflow_count'].any() and not frame['flags'].any()
    assert frame['contact_cand'].shape == forces.shape == (len(contacts), 2)
    for env, mapping in enumerate(match.slot_to_mj):
        contact, row = contacts[env], rows[env]
        count = len(contact['geom'])
        assert frame['ncon'][env] == count == len(row['id'])
        assert set(mapping) == set(range(count)) and set(mapping.values()) == set(range(count))
        order = [mapping[slot] for slot in range(count)]
        if dtype == np.float64:
            np.testing.assert_array_equal(order, np.argsort(contact['dist'], kind='stable'))
        elif count == 2:
            depths = contact['dist'][order]
            assert depths[0] - depths[1] <= 16 * np.finfo(dtype).eps * np.max(np.abs(depths))
        for slot, index in enumerate(order):
            address = contact['efc_address'][index]
            assert address >= 0 and row['id'][address] == index
            assert frame['efc_id'][env, slot] == slot, 'row slot'
            assert frame['efc_type'][env, slot] == row['type'][address]
            pair = tuple(contact['geom'][index])
            assert tuple(frame['contact_geom'][env, slot]) == pair
            assert pair == (0, frame['contact_cand'][env, slot] + 1), 'candidate owner'
            forces[env, slot] = row['force'][address]
    active = np.arange(2) < frame['ncon'][:, None]
    np.testing.assert_array_equal(frame['efc_active'], active)
    np.testing.assert_array_equal(frame['contact_cand'][~active], -1)
    np.testing.assert_array_equal(frame['efc_force'][~active], 0)
    reports = metrics.match_rows(mjm, rows, contacts, frame, match, 'constraint_assemble', rules, dtype.name,
                                 dtype, fields=('J', 'pos', 'margin', 'D', 'aref'))
    for report in reports:
        assert report.ok, report.line()
    expected = dict(efc_force=forces, qfrc_constraint=generalized, qacc=acceleration)
    testing.assert_fields(frame, expected, 'solve_newton@validation', dtype=dtype)
    if dtype == np.float32:
        for name in ('efc_force', 'qfrc_constraint'):
            reference = expected[name]
            error = np.abs(frame[name] - reference) / (1 + np.abs(reference))
            assert error.max() <= 16 * np.finfo(dtype).eps, (name, error.max())


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def scene(request):
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics
        from tests.support.mujoco_reference import mjref

        mjm = mujoco.MjModel.from_xml_string(XML)
        if request.param == np.float32:
            mjm = mjref.round_model_f32(mjm)
        yield mjm, loader.put_model(mjm).cast(request.param), metrics.Tolerances.load()


def _trace(scene, case):
    mjm, model, rules = scene
    sources = list(_sources(mjm, model.dtype, case))
    initial = loader.put_data(mjm, sources, model, model.dtype)
    frames = []

    def forward(dynamics, data):
        result = launcher.run_plan(dynamics, data, device='reference', nstep=0)
        frame = loader.get_data(dynamics, result)
        assert frame['qpos'].dtype == frame['qvel'].dtype == model.dtype
        frames.append(frame)
        return result

    integrate_rk4.run(model, forward(model, initial), forward=forward)
    assert len(frames) == 4
    for name in ('time', 'qpos', 'qvel'):
        np.testing.assert_array_equal(frames[0][name], getattr(initial, name))
    for stage, frame in enumerate(frames):
        if stage:
            _check_input(mjm, frames[0], frames[stage - 1], frame, (0, .5, .5, 1)[stage])
        _check_stage(mjm, frame, rules)
    return frames


@pytest.mark.parametrize('case', [*PATHS, 'grid'])
def test_row_identity(scene, case):
    frames = _trace(scene, case)
    owners = [tuple(frame['contact_cand'][0, :frame['ncon'][0]]) for frame in frames]
    if case == 'swap':
        assert owners[0] == owners[2] == owners[1][::-1] and len(owners[0]) == 2
    elif case == 'replace':
        assert len(owners[0]) == len(owners[1]) == 2 and len(set(owners[0]) & set(owners[1])) == 1
    elif case == 'alternate':
        assert len(owners[0]) == len(owners[1]) == 1 and owners[0] != owners[1]
    elif case == 'return':
        assert owners[0] == owners[3] and owners[0] and not any(owners[1:3])
    elif case == 'move':
        assert len(set(owners)) == 1 and len(owners[0]) == 2
        assert np.all(frames[0]['contact_pos'][0, :, 0] != frames[1]['contact_pos'][0, :, 0])
    elif case == 'empty':
        assert not any(owners)
    elif case == 'tie':
        assert frames[0]['contact_dist'][0, 0] == frames[0]['contact_dist'][0, 1]
    else:
        assert len(frames[0]['ncon']) == len(GRID)
        assert np.any(frames[0]['contact_cand'] != frames[1]['contact_cand'])


@pytest.mark.parametrize(('field', 'reason'), [
    ('contact_cand', 'candidate owner'), ('efc_id', 'row slot'), ('efc_J', 'efc_J'),
    ('qfrc_constraint', 'qfrc_constraint'),
])
def test_reject_previous_slots(scene, field, reason):
    mjm, _, rules = scene
    _, previous, current, _ = _trace(scene, 'swap')
    old_order = previous['contact_cand'][0].tolist()
    old_slots = [old_order.index(owner) for owner in current['contact_cand'][0]]
    assert old_slots == [1, 0]
    if field == 'qfrc_constraint':
        wrong = previous[field].copy()
    else:
        wrong = current[field][:, old_slots].copy()
    stale = current | {field: wrong}
    with pytest.raises(AssertionError, match=reason):
        _check_stage(mjm, stale, rules)
