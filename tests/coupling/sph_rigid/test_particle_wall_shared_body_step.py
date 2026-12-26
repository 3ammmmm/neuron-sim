"""Two live exchanges, one free body and one Euler commit."""

from inspect import signature
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports, mpm_rigid_step
from neuron_sim.coupling.sph_rigid import sph_rigid_step
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.sim import Sim
from tests.coupling.sph_rigid import test_sph_rigid_step_behaviour as fluid
from tests.coupling.mpm_rigid import test_mpm_rigid_step_behaviour as grid
from tests.support.cases.sph_exchange_reference import _rotation
from tests.support.cases.mpm_exchange_reference import Interval, _contact, _deposit, check_interval
from tests.coupling.mpm_rigid.test_mpm_rigid_ports import _scene as particle_scene
from tests.sph.core.test_sph_step_entry import _check, _compiled

XML = grid.XML.replace('<joint type="slide" axis="0 1 0"/>', '<freejoint/>').replace('mass="4"', 'mass="2"')
MPM = ('coupling_point_motion',) * 2 + tuple(stage.segment for stage in mpm_rigid_ports.STAGES) + (
    'coupling_wrench_merge', 'coupling_generalized_load', 'acceleration', 'integrate_euler')


def _scene(count):
    sim = Sim(XML, count, device='sim')
    _, particles = particle_scene(count)
    particles.fixed[:, 1] = False
    particles.body_mass[:] = 2
    particles.particle_mass[:] *= .25
    anchors = np.zeros_like(particles.point)
    anchors[:, 0, 0] = .25
    fields = {spec.name: getattr(particles, spec.name) for spec in mpm_rigid_ports.build(sim._model).state}
    _, water, local, owner = fluid.scene('sim', count)
    water.dt[:] = fields['dt']
    water.pos[:] += [1, 1, 2]
    owner[:] = 1
    wall = Sim(XML, count, device='sim')
    sph_rigid_step.enable(wall, fluid.CONFIG, water, boundary_local=local, wall_body_id=owner)
    step_extension.enable(sim, *step_extension.declarations(wall._model), mpm_rigid_step.extension(sim._model),
                          **step_extension.read_state(wall), local_anchor=anchors, **fields)
    speed = np.zeros((count, 6), np.float32)
    speed[:, 0] = .125 + np.arange(count) / 1024
    speed[:, 1] = .25
    speed[:, 5] = -.375
    sim.write(qvel=speed)
    return sim, local, owner


def _advance(sim, compile_leaf):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as sph_rigid_exchange

    names, inputs, mechanics = [], [], {}
    simulate = _conv.Kernel.simulate_batch
    bind = sph_rigid_exchange.bind
    execute = mpm_rigid_step._simulate

    def capture(*args):
        inputs.append(signature(bind).bind(*args).arguments)
        return bind(*args)

    def record(kernel, data, launch):
        if kernel.segment in ('acceleration', 'integrate_euler'):
            mechanics[kernel.segment] = kernel, data
        return execute(kernel, data, launch)

    def launch(kernel, *args):
        if kernel.segment == 'check_state' or (not names and kernel.segment != 'coupling_point_motion'):
            return simulate(kernel, *args)
        names.append(kernel.segment)
        if compile_leaf:
            return compile_leaf(kernel, *args)
        return simulate(kernel, *args)

    with pytest.MonkeyPatch.context() as patch, _testing.simulator_only():
        stages = grid._record(patch)
        patch.setattr(sph_rigid_exchange, 'bind', capture)
        patch.setattr(mpm_rigid_step, '_simulate', record)
        patch.setattr(_conv.Kernel, 'simulate_batch', launch)
        sim.step()
    batches = (sim._data.nenv + 127) // 128
    assert names == [name for name in fluid.LEAVES + MPM for _ in range(batches)]
    segments = [step['segment'] for step in launcher.last_run()['steps']]
    assert segments[-3:] == ['sph_rigid_step', 'check_state', 'mpm_rigid_step']
    entry = stages[0]
    interval = Interval(entry.time, entry.time + entry.dt, entry.env_id, entry.particle_id, *stages)
    args, = inputs
    return interval, args, mechanics


@pytest.fixture(scope='module', params=['nki-1', 'nki-7', 'nki-129', 'trn2-7'])
def trajectory(request, tmp_path_factory):
    backend, size = request.param.split('-')
    count = int(size)
    compile_leaf = _compiled(tmp_path_factory.mktemp('joint')) if backend == 'trn2' else None
    sim, local, owner = _scene(count)
    frames = []
    for turn in range(2):
        rows = np.arange(count) % 4
        mpm = (turn == 0) | (rows < 2)
        sph = (turn == 0) | (rows % 2 == 0)
        sim._data = sim._data.replace(enabled=np.stack((mpm, np.zeros_like(mpm)), axis=1))
        step_sph.write(sim, boundary_pair_valid=np.repeat(sph[:, None], 2, axis=1))
        water, before, reference, expected = fluid.replay(sim, local, owner)
        interval, args, mechanics = _advance(sim, compile_leaf)
        after = sim.read('qpos', 'qvel', 'time', 'qfrc_constraint', 'qfrc_smooth')
        frames.append(SimpleNamespace(interval=interval, args=args, mechanics=mechanics, before=before, after=after,
                                      state=step_extension.read_state(sim), water=water,
                                      result=step_sph.read_state(sim),
                                      reference=reference, expected=expected, mpm=mpm, sph=sph, compile=compile_leaf))
    return frames


@pytest.mark.simulator
@pytest.mark.compiled
def test_grid(trajectory):
    for frame in trajectory:
        check_interval(frame.interval, grid.SHAPE)
        for name in ('particle_position', 'particle_velocity', 'particle_version', 'grid_velocity', 'reaction'):
            assert_array_equal(frame.state[name], getattr(frame.interval.committed, name))
        assert_array_equal(frame.state['contact_version'], frame.interval.entry.contact_version + 1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_water(trajectory):
    for frame in trajectory:
        _check(frame.result, frame.expected, slice(None))
        for name in ('pos', 'vel', 'boundary_pair', 'boundary_pair_valid'):
            assert_array_equal(frame.args[name.removeprefix('boundary_')], getattr(frame.water, name))
        assert_array_equal(frame.args['fluid_density'], frame.result.density)
        fluid.close(frame.state['sph_sample_reaction'], frame.reference.output['reaction'])
        fluid.close(frame.result.reaction, frame.reference.output['reaction'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_same_body_version(trajectory):
    for frame in trajectory:
        entry = frame.interval.entry
        assert_array_equal(frame.args['wall_body_id'], 1)
        assert_array_equal(entry.boundary_body_id[:, 0], entry.rigid_id[:, 1])
        assert_array_equal(frame.args['dt'], entry.dt)
        assert_array_equal(frame.before['time'], frame.interval.start)
        assert_array_equal(frame.after['time'], frame.interval.stop)
        for name, field in zip(('xpos', 'xquat', 'velocity', 'omega'),
                               ('rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega'), strict=True):
            assert_array_equal(frame.args[name], getattr(entry, field))
            fluid.close(frame.args[name][:, 1:], frame.reference.entry[name])
        for name in ('wall_center', 'wall_vel', 'wall_omega', 'boundary_pos'):
            fluid.close(getattr(frame.result, name), getattr(frame.expected, name))
        fluid.close(frame.state['sph_sample_velocity'], frame.reference.output['boundary_vel'])
        arm = _rotation(frame.before['qpos'][:, 3:])[:, :, 0] * .25
        active = frame.mpm
        fluid.close(entry.point[active, 0], (frame.before['qpos'][:, :3] + arm)[active])
        fluid.close(frame.state['point_velocity'], frame.interval.response.wall_velocity)


@pytest.mark.simulator
@pytest.mark.compiled
def test_continuity(trajectory):
    first, second = trajectory
    for name in ('qpos', 'qvel', 'time'):
        assert_array_equal(second.before[name], first.after[name])
    for name in ('particle_position', 'particle_velocity', 'particle_version', 'contact_version'):
        assert_array_equal(getattr(second.interval.entry, name), first.state[name])
    for name in ('pos', 'vel', 'cache_pair', 'cache_pos', 'generation'):
        assert_array_equal(getattr(second.water, name), getattr(first.result, name))


def _loads(frame):
    entry = frame.interval.entry
    nodes, _, mass, momentum = _deposit(entry, grid.SHAPE)
    *_, linear, angular = _contact(entry, nodes, mass, momentum)
    return ((linear[:, 1], angular[:, 1]), (frame.reference.body_impulse[:, 0], frame.reference.body_angular[:, 0]))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('source', ['mpm', 'sph'])
def test_impulse_and_exit(trajectory, source):
    for frame in trajectory:
        is_grid = source == 'mpm'
        active = getattr(frame, source)
        linear, angular = _loads(frame)[0 if is_grid else 1]
        fields = ('merged_impulse', 'merged_moment') if is_grid else ('sph_impulse', 'sph_angular_impulse')
        for name, expected in zip(fields, (linear, angular), strict=True):
            value = frame.state[name]
            assert_array_equal(value[:, 0], 0)
            assert_array_equal(value[~active, 1], 0)
            assert_array_equal(np.any(value[:, 1] != 0, axis=1), active)
            fluid.close(value[:, 1], expected)
        if is_grid:
            mass = frame.interval.entry.particle_mass
            change = frame.state['particle_velocity'].astype(float) - frame.interval.entry.particle_velocity
        else:
            mass = frame.water.mass
            change = frame.result.vel.astype(float) - frame.water.vel
        fluid.close((mass[..., None] * change).sum(axis=1), -linear)


def _generalized(frame):
    rotation = _rotation(frame.before['qpos'][:, 3:])
    return [np.column_stack((linear, np.einsum('eji,ej->ei', rotation, angular)))
            for linear, angular in _loads(frame)]


@pytest.mark.simulator
@pytest.mark.compiled
def test_joint_rhs(trajectory):
    for frame in trajectory:
        pic, wall = _generalized(frame)
        step = frame.interval.entry.dt[:, None]
        _, rhs = frame.mechanics['acceleration']
        _, euler = frame.mechanics['integrate_euler']
        assert_array_equal(rhs.qfrc_applied, frame.state['qfrc_coupling'])
        assert_array_equal(rhs.qfrc_actuator, frame.after['qfrc_constraint'])
        assert_array_equal(rhs.qfrc_passive, frame.after['qfrc_smooth'])
        max(fluid.close(rhs.qfrc_passive, 0.), fluid.close(rhs.qfrc_applied, pic / step),
            fluid.close(rhs.qfrc_actuator, wall / step),
            fluid.close(euler.qfrc_smooth, (pic + wall) / step))
        for name in ('qpos', 'qvel', 'time'):
            assert_array_equal(getattr(euler, name), frame.before[name])


def _velocity(frame):
    pic, wall = _generalized(frame)
    return frame.before['qvel'] + (pic + wall) / np.array([2., 2., 2., 1., 1., 1.])


def _verify_velocity(frame, actual):
    expected = _velocity(frame)
    error = abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(expected)))
    assert ratio.max() <= 1, 'rigid velocity'


@pytest.mark.simulator
@pytest.mark.compiled
def test_joint_momentum(trajectory):
    for frame in trajectory:
        _verify_velocity(frame, frame.after['qvel'])
        rigid = 2 * (frame.after['qvel'][:, :3].astype(float) - frame.before['qvel'][:, :3])
        entry = frame.interval.entry
        pic = frame.state['particle_velocity'].astype(float) - entry.particle_velocity
        water = frame.result.vel.astype(float) - frame.water.vel
        fluid.close(rigid + (entry.particle_mass[..., None] * pic).sum(axis=1)
                    + (frame.water.mass[..., None] * water).sum(axis=1), 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_joint_pose(trajectory):
    for frame in trajectory:
        pose = frame.before['qpos'].astype(float)
        velocity = _velocity(frame)
        step = frame.interval.entry.dt
        pose[:, :3] += step[:, None] * velocity[:, :3]
        for quat, spin, dt in zip(pose[:, 3:], velocity[:, 3:], step, strict=True):
            mujoco.mju_quatIntegrate(quat, spin, dt)
        fluid.close(frame.after['qpos'], pose)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['omit_mpm', 'omit_sph', 'double_step'])
def test_reject_fault(trajectory, fault):
    from neuron_sim.runtime import conv as _conv

    frame = trajectory[0]
    _verify_velocity(frame, frame.after['qvel'])
    acceleration, rhs = frame.mechanics['acceleration']
    integrate, initial = frame.mechanics['integrate_euler']
    launch = frame.compile or _conv.Kernel.simulate_batch
    if fault == 'double_step':
        initial = initial.replace(**{name: frame.after[name] for name in ('qpos', 'qvel', 'time')})
    else:
        name = 'qfrc_applied' if fault == 'omit_mpm' else 'qfrc_actuator'
        wrong = rhs.replace(**{name: np.zeros_like(getattr(rhs, name))})
        total = mpm_rigid_step._simulate(acceleration, wrong, launch)
        initial = initial.replace(qacc=total.qacc_smooth, qfrc_smooth=total.qfrc_smooth)
    bad = mpm_rigid_step._simulate(integrate, initial, launch)
    with pytest.raises(AssertionError, match='rigid velocity'):
        _verify_velocity(frame, bad.qvel)
