"""Persistent elliptic contacts at the four actual reference RK4 derivative calls."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.rigid.integrators import test_rk4_contact_stage_handoffs as stages

SUPPORT = {
    'sphere': '<geom size=".5"/>',
    'hinge': '''<body><joint axis="1 0 0"/><geom type="box" size="1 1 .125" mass="4"/></body>''',
}
XML = '''<mujoco><option integrator="RK4" timestep=".004" cone="elliptic">
  <flag warmstart="disable"/></option><worldbody>{}
  <body><freejoint/><geom size=".25" mass="1"/></body></worldbody></mujoco>'''


def _sources(mjm, kind, dtype, count):
    rng = np.random.default_rng(1055)
    angles = np.linspace(-.85, .85, 25)
    gaps = np.linspace(-.035, -.012, 25)
    angles[5] = -np.pi / 6
    angles[12] = np.pi / 6
    for lane in range(count):
        state = mujoco.MjData(mjm)
        angle = angles[lane % len(angles)]
        gap = gaps[lane % len(gaps)] if lane != 26 else .1
        normal = np.array([0, -np.sin(angle), np.cos(angle)])
        tangent = np.cross([1, 0, 0], normal)
        if kind == 'hinge':
            state.qpos[0], state.qvel[0] = angle, 2.
            center = (.375 + gap) * normal + .125 * tangent
        else:
            center = (.75 + gap) * normal
        quat = rng.normal(size=4)
        state.qpos[-7:-4] = center
        state.qpos[-4:] = quat / np.linalg.norm(quat)
        state.qvel[-6:-3] = -.5 * normal + tangent * rng.uniform(.8, 1.6) + [.6, 0, 0]
        state.qvel[-3:] = rng.uniform(-1, 1, 3)
        if lane == 24:
            slip = -.001 if kind == 'sphere' else 2 * (.125 + gap / 2) - .003
            state.qvel[-6:-3] = -.5 * normal + slip * tangent + [.6, 0, 0]
            state.qvel[-3:] = 0
        if lane >= 25:
            state.qvel[:] = 0
        state.qpos[:] = state.qpos.astype(dtype)
        state.qvel[:] = state.qvel.astype(dtype)
        yield state


@pytest.fixture(scope='module', params=['sphere', 'hinge'])
def kind(request):
    return request.param


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def batch(kind, request):
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics
        from tests.support.mujoco_reference import mjref
        from tests.support.mujoco_reference import segments

        dtype = request.param
        solver = segments.get('solve_cg')
        mjm = mujoco.MjModel.from_xml_string(XML.format(SUPPORT[kind]))
        mjm = mjref.with_options(mjm, {**solver.opt, **solver.variants['validation']})
        if dtype == np.float32:
            mjm = mjref.round_model_f32(mjm)
        model = loader.put_model(mjm).cast(dtype)
        traces = {}
        for count in (1, 27):
            initial = loader.put_data(mjm, list(_sources(mjm, kind, dtype, count)), model, dtype)
            frames, _ = stages._numpy_ref(model, initial)
            for frame in frames:
                frame['efc_vel'] = (frame['efc_J'] @ frame['qvel'][..., None])[..., 0]
            traces[count] = frames
        yield mjm, metrics.Tolerances.load(), traces


def _tied_contacts(contacts, frame):
    """Enumerate the two C-normal bases when re-normalization obscures a seed tie."""
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import segments

    threshold = segments.FRAME_SEED_Y
    tied = list(contacts)
    for lane, contact in enumerate(contacts):
        if not len(contact['frame']):
            continue
        normal = contact['frame'][0, :3]
        if abs(abs(normal[1]) - threshold) <= 16 * np.finfo(np.float32).eps * threshold:
            got = frame['contact_frame'][lane, 0].ravel()
            candidates = [metrics.make_frame(normal, seed) for seed in ('y', 'z')]
            basis = min(candidates, key=lambda candidate: np.linalg.norm(candidate - got))
            tied[lane] = dict(contact, frame=basis[None])
    return tied


def _reference(mjm, frame, tols):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    dtype = frame['qpos'].dtype
    states, contacts, replay = [], [], []
    for position, velocity, time in zip(frame['qpos'], frame['qvel'], frame['time'], strict=True):
        state = mujoco.MjData(mjm)
        state.qpos[:], state.qvel[:], state.time = position, velocity, time
        mujoco.mj_fwdPosition(mjm, state)
        states.append(state)
        contacts.append(mjref.contacts(mjm, state))
        if dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contacts[-1]))
    matched = metrics.match_contacts(mjm, contacts, frame, 'contact_assemble', tols, dtype.name, dtype,
                                     params=True, replay=replay or None)
    if replay and {result.field for result in matched.results if not result.ok} == {'contact_frame'}:
        contacts = _tied_contacts(contacts, frame)
        matched = metrics.match_contacts(mjm, contacts, frame, 'contact_assemble', tols, dtype.name, dtype,
                                         params=True, replay=replay)
    for result in matched.results:
        assert result.ok, result.line()
    for lane, state in enumerate(states):
        assert frame['ncon'][lane] == state.ncon
        assert np.count_nonzero(frame['efc_active'][lane]) == state.nefc == 3 * state.ncon
        if state.ncon and dtype == np.float32:
            state.contact.frame[:] = contacts[lane]['frame']
            for env, index, _, alternate in matched.seed:
                if env == lane:
                    state.contact[index].frame[:] = alternate
            mujoco.mj_makeConstraint(mjm, state)
            mujoco.mj_projectConstraint(mjm, state)
        mujoco.mj_fwdVelocity(mjm, state)
        mujoco.mj_fwdActuation(mjm, state)
        mujoco.mj_fwdAcceleration(mjm, state)
    rows = [mjref.efc(mjm, state, carried=True) for state in states]
    checks = metrics.match_rows(mjm, rows, contacts, frame, matched, 'constraint_assemble', tols, dtype.name,
                                dtype, fields=('J', 'pos', 'margin', 'vel', 'aref'))
    for result in checks:
        assert result.ok, result.line()
    return states


def _check_stage(mjm, frames, stage):
    initial, previous, current = frames[0], frames[stage - 1], frames[stage]
    step = mjm.opt.timestep * (.5 if stage < 3 else 1.)
    position = initial['qpos'].astype(np.float64)
    for lane, row in enumerate(position):
        jacobian = np.empty((3, 3))
        mujoco.mjd_subQuat(previous['qpos'][lane, -4:], row[-4:], jacobian, None)
        rate = previous['qvel'][lane].astype(np.float64)
        rate[-3:] = jacobian @ rate[-3:]
        mujoco.mj_integratePos(mjm, row, rate, step)
    expected = dict(qpos=position, qvel=initial['qvel'] + step * previous['qacc'], time=initial['time'] + step)
    testing.assert_fields(current, expected, 'integrate_rk4', dtype=current['qpos'].dtype)


@pytest.mark.parametrize('count', [1, 27])
def test_transport(batch, count):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, tols, traces = batch
    frames = traces[count]
    normals = []
    for stage, frame in enumerate(frames):
        dtype = frame['qpos'].dtype
        if stage:
            _check_stage(mjm, frames, stage)
        states = _reference(mjm, frame, tols)
        normals.append(np.stack([state.contact[0].frame[:3] for state in states[:25]]))
        for lane, state in enumerate(states):
            assert state.ncon == (lane != 26)
            if state.ncon:
                np.testing.assert_array_equal(state.contact.geom, [[0, 1]] if mjm.nv == 6 else [[1, 0]])
            if dtype == np.float32:
                mjref.round_data_f32(state)
            active = frame['efc_active'][lane].astype(bool)
            checks = metrics.check_solve_outcome(
                mjm, state, stages.SOLVE, tols, dtype.name, qacc=frame['qacc'][lane],
                efc_force=frame['efc_force'][lane, active], qfrc_constraint=frame['qfrc_constraint'][lane])
            for result in checks:
                assert result.ok, f'{stage=} {lane=}: {result.line()}'
    assert np.all(np.linalg.norm(np.diff(normals, axis=0), axis=-1) > 0)
    assert np.all(np.linalg.norm(normals[-1] - normals[0], axis=-1) > .001)
    assert np.all(np.linalg.norm(frames[0]['efc_vel'][:25, 1:], axis=-1) > 0)
    initial = frames[0]
    power = np.sum(initial['qfrc_constraint'][:25] * initial['qvel'][:25], axis=1)
    normal_power = initial['efc_force'][:25, 0] * initial['efc_vel'][:25, 0]
    assert np.all(power < normal_power)


@pytest.mark.parametrize('rows', [slice(1), slice(None)], ids=['normal', 'whole_frame'])
def test_reject_frozen_normal(batch, rows):
    mjm, tols, traces = batch
    initial, _, _, current = traces[1]
    _reference(mjm, current, tols)
    frozen = current['contact_frame'].copy()
    frozen[..., rows, :] = initial['contact_frame'][..., rows, :]
    with pytest.raises(AssertionError, match='contact_frame'):
        _reference(mjm, dict(current, contact_frame=frozen), tols)


def test_reject_previous_slip(batch):
    mjm, tols, traces = batch
    previous, current, _, _ = traces[27]
    _reference(mjm, current, tols)
    mixed = current['efc_vel'].copy()
    mixed[:, 1:] = previous['efc_vel'][:, 1:]
    with pytest.raises(AssertionError, match='efc_vel'):
        _reference(mjm, dict(current, efc_vel=mixed), tols)


def test_reject_arbitrary_tangents_at_seed_tie(batch):
    from tests.support.mujoco_reference import segments

    mjm, tols, traces = batch
    initial = traces[27][0]
    states = _reference(mjm, initial, tols)
    normal = states[5].contact[0].frame[:3]
    assert abs(abs(normal[1]) - segments.FRAME_SEED_Y) <= 16 * np.finfo(np.float32).eps * segments.FRAME_SEED_Y
    wrong = initial['contact_frame'].copy()
    wrong[5, 0, 1:] = np.array([[0, 1], [-1, 0]]) @ wrong[5, 0, 1:]
    with pytest.raises(AssertionError, match='contact_frame'):
        _reference(mjm, dict(initial, contact_frame=wrong), tols)
