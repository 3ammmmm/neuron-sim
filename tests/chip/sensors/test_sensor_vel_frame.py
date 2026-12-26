"""Power of the same parent reaction measured at two eccentric mounts."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader

pytestmark = pytest.mark.chip

CHANNELS = ('velocimeter', 'gyro', 'force', 'torque')
SENSORS = ''.join(f'<{kind} site="{site}"/>' for site in ('a', 'b') for kind in CHANNELS)
XML = f'''<mujoco>
  <option gravity="0 0 0"/>
  <worldbody><body name="rotor">
    <freejoint/><geom type="sphere" mass="1.25" size=".25" contype="0" conaffinity="0"/>
    <site name="a" pos=".25 -.5 .125" quat=".5 .5 .5 .5"/>
    <site name="b" pos="-.375 .25 .5" quat=".5 -.5 -.5 -.5"/>
  </body></worldbody>
  <sensor>{SENSORS}</sensor>
</mujoco>'''


def _frame(scene, case, lane):
    state = mujoco.MjData(scene)
    scale = 1 + lane / 128
    state.qpos[:3] = [scale, -.5, .25]
    if case != 'rotation':
        state.qvel[:3] = np.array([2, -1, 1]) * scale
    if case != 'translation':
        state.qvel[3:] = np.array([1, 2, -1]) * scale
    mujoco.mj_forward(scene, state)
    assert state.nefc == 0 and not state.qacc.any()
    couple = [-2, -3, 1] if case == 'cancel' else [2, 1, -3]
    state.xfrc_applied[1] = np.array([3, -2, 1, *couple]) * (2 - lane / 256)
    mujoco.mj_sensorVel(scene, state)
    mujoco.mj_rnePostConstraint(scene, state)
    mujoco.mj_sensorAcc(scene, state)
    motion = np.empty(6)
    mujoco.mj_objectVelocity(scene, state, mujoco.mjtObj.mjOBJ_BODY, 1, motion, 0)
    center = np.stack((motion[3:], motion[:3], -state.xfrc_applied[1, :3], -state.xfrc_applied[1, 3:]))
    return state, center


@pytest.fixture(scope='module')
def rig():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference.kernel_compare import metrics

        scene = mujoco.MjModel.from_xml_string(XML)
        model = loader.put_model(scene)
        yield scene, model, metrics, metrics.Tolerances.load().for_model('*')


def _measure(rig, case, count):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame
    from neuron_sim.sensors.core.sensor_vel_frame import kernel as sensor_vel_frame

    STAGES = (sensor_vel_frame, rne_postconstraint, sensor_acc_frame)
    scene, model, metrics, bounds = rig
    states, centers = zip(*(_frame(scene, case, lane) for lane in range(count)), strict=True)
    want = np.stack([state.sensordata for state in states]).reshape(count, 2, 4, 3)
    entry = loader.put_data(scene, states, model, np.float32)
    outputs = (*rne_postconstraint.BINDING.writes, 'sensordata')
    data = entry.replace(**{name: np.full_like(getattr(entry, name), np.nan) for name in outputs})
    batches = [min(128, count - start) for start in range(0, count, 128)]
    times = {}
    for stage in STAGES:
        segment = stage.BINDING.segment
        resident = launcher.run_segment(model, data, segment, device='trn')
        if times:
            assert resident is data
        data = resident
        record = launcher.last_run()
        assert record['executed'] == 'chip'
        launches = record['launches']
        assert [item['nenv'] for item in launches] == batches
        for item in launches:
            assert item['executed'] == 'chip' and item['kernel'] == segment
            assert item['seconds'] > 0 and item['sbuf_peak'] <= _conv.CAPACITY
        times[segment] = [item['seconds'] for item in launches]
    raw = _testing.resident_view(model, data).read('sensordata')['sensordata'].reshape(want.shape)
    errors = {}
    budget = np.empty_like(want)
    for index, kind in enumerate(CHANNELS):
        segment = 'sensor_vel_frame' if index < 2 else 'sensor_acc_frame'
        floor, tolerance = bounds.lookup(segment, 'sensordata', 'float32')
        reference = want[:, :, index]
        score = metrics.check_array('sensordata', raw[:, :, index], reference, floor, tolerance, np.float32)
        assert score.ok and score.n == reference.size, (kind, score.line())
        budget[:, :, index] = (abs(reference) + floor) * tolerance
        errors[kind] = float(score.err)
    axes = entry.site_xmat.reshape(count, 2, 3, 3).astype(float)
    arms = entry.site_xpos.astype(float) - entry.xipos[:, 1:2]
    report = dict(case=case, batches=batches, seconds=times, scaled_error=errors, first_local=raw[0].tolist())
    return raw.astype(float), axes, arms, np.stack(centers)[:, None], budget, report


def _to_center(local, axes, arms):
    world = local @ axes.swapaxes(-1, -2)
    world[:, :, 0] -= np.cross(world[:, :, 1], arms)
    world[:, :, 3] += np.cross(arms, world[:, :, 2])
    return world


def _terms(vectors):
    return np.sum(vectors[..., :2, :] * vectors[..., 2:, :], axis=-1)


def _check(local, center, arms, reference, budget):
    """Propagate the four reference boxes through rotations, shifts and dot products."""
    radius = np.linalg.norm(budget, axis=-1)
    distance = np.linalg.norm(arms, axis=-1)
    radius[..., 0] += distance * radius[..., 1]
    radius[..., 3] += distance * radius[..., 2]
    expected = _terms(reference).sum(axis=-1)
    norms = np.linalg.norm(reference, axis=-1)
    bound = (radius[..., :2] * norms[..., 2:] + (norms[..., :2] + radius[..., :2]) * radius[..., 2:]).sum(axis=-1)
    powers = np.stack([_terms(local).sum(axis=-1), _terms(center).sum(axis=-1)])
    assert np.all(abs(powers - expected) <= bound), 'power'
    residual = np.linalg.norm(center - reference, axis=-1)
    assert np.all(residual <= radius), 'center vectors'
    return powers, expected


@pytest.fixture(scope='module')
def mixed(rig):
    return _measure(rig, 'mixed', 129)


@pytest.mark.parametrize(('case', 'count'), [('translation', 1), ('rotation', 7), ('mixed', 129), ('cancel', 129)])
def test_site_power(rig, mixed, case, count):
    local, axes, arms, reference, budget, report = mixed if case == 'mixed' else _measure(rig, case, count)
    center = _to_center(local, axes, arms)
    powers, expected = _check(local, center, arms, reference, budget)
    terms = _terms(reference)
    if case == 'cancel':
        assert np.all(terms != 0) and np.all(expected == 0)
        assert np.all(abs(_terms(local)) > 0)
    else:
        assert np.all(expected != 0)
    if case == 'rotation':
        assert np.all(terms[..., 0] == 0) and np.all(_terms(local)[..., 0] != 0)
    if case == 'translation':
        assert np.all(terms[..., 1] == 0)
    report.update(first_power=powers[:, 0].tolist(), first_center_terms=terms[0, 0].tolist(),
                  max_power_error=float(abs(powers - expected).max()))


@pytest.mark.parametrize('fault', ['omit_velocity', 'omit_moment', 'omit_both', 'inverse', 'ignore_axes'])
def test_reject_fault(mixed, fault):
    local, axes, arms, reference, budget, _ = mixed
    if fault == 'inverse':
        axes = axes.swapaxes(-1, -2)
    elif fault == 'ignore_axes':
        axes = np.broadcast_to(np.eye(3), axes.shape)
    center = _to_center(local, axes, arms)
    unshifted = local @ axes.swapaxes(-1, -2)
    if fault in ('omit_velocity', 'omit_both'):
        center[:, :, 0] = unshifted[:, :, 0]
    if fault in ('omit_moment', 'omit_both'):
        center[:, :, 3] = unshifted[:, :, 3]
    reason = 'power' if fault in ('omit_velocity', 'omit_moment') else 'center vectors'
    with pytest.raises(AssertionError, match=reason):
        _check(local, center, arms, reference, budget)
