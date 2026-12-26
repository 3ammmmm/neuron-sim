"""Position and velocity sensors inside the whole fused step.

The quadruped has joint position and velocity sensors, a gyro, a frame quaternion and an accelerometer, and
stands on a height field. Its whole step is one fused program: the position and velocity sensor families run
in the program's smooth phase and give the same bytes as the segment-by-segment step.
"""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from tests.runtime.fused.test_fused_step import identical
from tests.support import fixtures as testing

SENSOR_SEGMENTS = ('sensor_pos_scalar', 'sensor_pos_frame', 'sensor_vel_scalar', 'sensor_vel_frame')
FIELDS = ('qpos', 'qvel', 'act', 'time', 'qacc', 'qacc_warmstart', 'sensordata', 'contact_dist', 'efc_force')


@pytest.fixture(autouse=True)
def enable_fusion():
    with plan.fused():
        yield


def quadruped(size, iterations=None):
    source = testing.model('quadruped')
    if iterations is not None:
        source.opt.iterations, source.opt.ls_iterations = iterations, 3
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, testing.states(source, size, 14), model, np.float32)


@pytest.mark.simulator
def test_groups_take_the_sensors():
    """The quadruped's step is a fusion candidate whose smooth group holds its four sensor families."""
    model, _ = quadruped(1)
    groups = plan.fusion_groups(plan.build_plan(model))
    assert groups, 'the quadruped step must be fusable'
    smooth, collision, constraints, finish = groups
    assert set(SENSOR_SEGMENTS) <= set(smooth)
    assert collision == ('contact_assemble',)
    assert 'sensor_acc_frame' in finish


@pytest.mark.simulator
def test_unknown_smooth_step_is_still_refused():
    """A smooth-phase segment outside the fused modules and sensor families keeps the plan unfused."""
    from neuron_sim.runtime.fused import fused_smooth

    model, _ = quadruped(1)
    schedule = plan.build_plan(model)
    steps = [plan.Step('segment', 'subtree_vel', step.stage, step.group) if step.name == 'sensor_vel_scalar'
             else step for step in schedule.steps]
    assert 'subtree_vel' not in fused_smooth.MODULES and 'subtree_vel' not in fused_smooth.SENSORS
    altered = plan.Plan(steps)
    altered.fusion_candidate, altered.cone_collision = True, False
    assert plan.fusion_groups(altered) == ()


@pytest.mark.simulator
@pytest.mark.parametrize('G,size', [(1, 5), (2, 130)])
def test_step_matches_segments(G, size):
    """The fused step, one or two environments per partition, gives the segment step's bytes."""
    from neuron_sim.runtime.fused import fused_step

    model, data = quadruped(size, iterations=2)
    expected = launcher.run_plan(model, data, device='sim')
    kernel = fused_step.build(model, G=G)
    assert kernel.G == G and 'sensordata' in kernel.writes
    actual = kernel.simulate(data)
    identical(vars(expected), vars(actual), FIELDS)
    assert np.any(actual.sensordata != data.sensordata)


@pytest.mark.simulator
@pytest.mark.parametrize('G,size', [(1, 5), (2, 130)])
def test_every_family_type_matches_segments(G, size):
    """Every sensor type of the four families (sensor scene, contacts off) gives the segment step's bytes."""
    import mujoco

    from neuron_sim import assets
    from neuron_sim.runtime.fused import fused_smooth, fused_step

    spec = mujoco.MjSpec.from_file(str(assets.MODELS_DIR / 'sensor' / 'sensor.xml'))
    sensor = mujoco.mjtSensor
    keep = {sensor.mjSENS_JOINTPOS, sensor.mjSENS_BALLQUAT, sensor.mjSENS_TENDONPOS, sensor.mjSENS_ACTUATORPOS,
            sensor.mjSENS_CLOCK, sensor.mjSENS_SUBTREECOM, sensor.mjSENS_MAGNETOMETER, sensor.mjSENS_CAMPROJECTION,
            sensor.mjSENS_FRAMEPOS, sensor.mjSENS_FRAMEXAXIS, sensor.mjSENS_FRAMEYAXIS, sensor.mjSENS_FRAMEZAXIS,
            sensor.mjSENS_FRAMEQUAT, sensor.mjSENS_JOINTVEL, sensor.mjSENS_TENDONVEL, sensor.mjSENS_ACTUATORVEL,
            sensor.mjSENS_BALLANGVEL, sensor.mjSENS_VELOCIMETER, sensor.mjSENS_GYRO, sensor.mjSENS_FRAMELINVEL,
            sensor.mjSENS_FRAMEANGVEL}
    for item in list(spec.sensors):
        if item.type not in keep:
            spec.delete(item)
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    source = spec.compile()
    assert {int(kind) for kind in source.sensor_type} == {int(kind) for kind in keep}
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, testing.states(source, size, 3), model, np.float32)
    groups = plan.fusion_groups(plan.build_plan(model))
    assert set(SENSOR_SEGMENTS) == {name for name in groups[0] if name in fused_smooth.SENSORS}
    expected = launcher.run_plan(model, data, device='sim')
    actual = fused_step.build(model, G=G).simulate(data)
    identical(vars(expected), vars(actual), FIELDS[:7])
    assert np.any(actual.sensordata != data.sensordata)


@pytest.mark.simulator
def test_group_fallback_keeps_sensors(monkeypatch):
    """When the whole step does not fit, the separate group launches would skip the sensors: segments run."""
    from neuron_sim.runtime import conv as _conv

    model, data = quadruped(3)
    events = []

    def prepare(model, data, name):
        events.append(name)
        if name == 'fused_step':
            raise _conv.CapacityError(name)

    def dispatch(model, data, name, device):
        return data, dict(segment=name, device=device, execution='chip', launches=[])

    monkeypatch.setattr(launcher, '_prepare_group', prepare)
    monkeypatch.setattr(launcher, '_dispatch', dispatch)
    launcher.run_plan(model, data, device='trn')
    assert events == ['fused_step']
    record = launcher.last_run()
    assert record['path'] == 'segments'
    assert record['fallback_reason'] == 'fused_step; position and velocity sensors need the whole fused step'
    assert set(SENSOR_SEGMENTS) <= {step['segment'] for step in record['steps']}
