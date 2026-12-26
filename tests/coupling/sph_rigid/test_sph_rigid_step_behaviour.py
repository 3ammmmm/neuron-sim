"""Public same-frame settlement, replayed from actual entry snapshots."""

from contextlib import nullcontext

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.sim import Sim
from tests.support.cases.sph_exchange_reference import Segment, _rotation, reference_step
from tests.sph.core.test_sph_step_entry import _check, _compiled, _reference
from tests.sph.core.test_sph_step_state import initial

XML = '''<mujoco><option gravity="0 0 0" timestep="0.015625"/>
<worldbody><body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
</body></worldbody></mujoco>'''
CONFIG = coupled.Config(2, 1, nboundary=1, nwall=1, nboundary_pair=2, viscosity=.125)
LEAVES = ('coupling_point_motion', 'sph_step_entry', 'sph_rigid_exchange', 'coupling_wrench_merge',
          'coupling_generalized_load', 'acceleration')


@pytest.fixture(scope='module', params=['reference', 'nki', 'trn2'])
def backend(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    compile_leaf = _compiled(tmp_path_factory.mktemp('coupling')) if request.param == 'trn2' else None
    simulate = _conv.Kernel.simulate_batch
    device = 'reference' if request.param == 'reference' else 'sim'

    def execute(sim):
        def launch(leaf, *args):
            if compile_leaf and leaf.segment in LEAVES:
                return compile_leaf(leaf, *args)
            return simulate(leaf, *args)

        with pytest.MonkeyPatch.context() as patch, (_testing.simulator_only() if device == 'sim' else nullcontext()):
            patch.setattr(_conv.Kernel, 'simulate_batch', launch)
            sim.step()
        records = launcher.last_run()['steps']
        solve, = [item for item in records if item['segment'] == coupled.BINDING.segment]
        assert not any(item['segment'] == 'step_sph' for item in records)
        if device == 'sim':
            batches = (sim._data.nenv + 127) // 128
            assert [item['kernel'] for item in solve['steps']] == [name for name in LEAVES for _ in range(batches)]

    return device, execute


def scene(device, count):
    sim = Sim(XML, nenv=count, device=device)
    data = initial(CONFIG, count)
    data.dt[:] = .015625
    data.pos[..., 0] = [.25, .75]
    data.pos[..., 1] = np.arange(count)[:, None] / 1024
    data.material_params[..., 1] = .5
    data.boundary_valid[:] = data.boundary_pair_valid[:] = True
    data.boundary_pair[:] = [[0, 0], [1, 0]]
    data.boundary_mass[:] = .5
    data.wall_id[:] = 0
    local = np.zeros_like(data.boundary_pos)
    local[..., 1] = .25
    owner = np.ones_like(data.wall_id)
    owner[1::3] = 0
    speed = np.zeros((count, 6), np.float32)
    speed[:, 0] = .125 + np.arange(count) / 512
    speed[:, 5] = -.375
    sim.write(qvel=speed)
    return sim, data, local, owner


def close(actual, expected):
    target = np.asarray(expected, float)
    ratio = np.abs(actual - target) / (1 + np.abs(target)) / (16 * np.finfo(np.float32).eps)
    assert np.max(ratio) <= 1, (np.max(ratio), np.unravel_index(np.argmax(ratio), ratio.shape))
    return np.max(ratio)


def replay(sim, local, owner):
    entry = coupled.read_state(sim)
    rigid = sim.read('qpos', 'qvel', 'time')
    pose, speed = rigid['qpos'], rigid['qvel']
    moving = owner[:, 0] == 1
    quat = pose[:, None, 3:].copy()
    quat[~moving] = [1, 0, 0, 0]
    center = np.where(moving[:, None, None], pose[:, None, :3], 0.)
    velocity = np.where(moving[:, None, None], speed[:, None, :3], 0.)
    spin = np.where(moving[:, None, None], speed[:, None, 3:], 0.)
    omega = np.einsum('ebij,ebj->ebi', _rotation(quat), spin)
    delta = entry.pos[:, :, None] - entry.pos[:, None, :]
    density = 315 / (64 * np.pi) * (np.maximum(1 - (delta.astype(float)**2).sum(-1), 0)**3).sum(-1)
    before = dict(pos=entry.pos, vel=entry.vel, valid=entry.valid, mass=entry.mass, fluid_density=density,
                  boundary_local=local, boundary_mass=entry.boundary_mass, boundary_valid=entry.boundary_valid,
                  wall_id=entry.wall_id, wall_body_id=np.zeros_like(owner), xpos=center, xquat=quat,
                  velocity=velocity, omega=omega, body_mass=np.full_like(owner, 2.), inertia=np.eye(3),
                  pair=entry.boundary_pair, pair_valid=entry.boundary_pair_valid, smoothing_length=1.,
                  reference_density=1., pressure_coefficient=.5, viscosity=CONFIG.viscosity)
    frame = reference_step(before, Segment(entry.dt, np.zeros_like(entry.vel), np.zeros_like(local)), rigid['time'])
    wall = entry.replace(boundary_pos=frame.output['boundary_pos'].astype(np.float32), wall_center=center,
                         wall_vel=velocity, wall_omega=omega.astype(np.float32))
    return entry, rigid, frame, _reference(CONFIG, wall)


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(backend, request):
    count = request.param
    device, execute = backend
    sim, data, local, owner = scene(device, count)
    coupled.enable(sim, CONFIG, data, boundary_local=local, wall_body_id=owner)
    frames = []
    for turn in range(2):
        if turn and count > 1:
            pairs = data.boundary_pair_valid.copy()
            pairs[2::3] = False
            step_sph.write(sim, boundary_pair_valid=pairs)
        entry, rigid, frame, expected = replay(sim, local, owner)
        execute(sim)
        result = coupled.read_state(sim)
        status = step_extension.read_state(sim)
        after = sim.read('qpos', 'qvel', 'time', 'qfrc_constraint')
        frames.append((entry, rigid, frame, expected, result, status, after))
    return owner[:, 0], frames


@pytest.mark.simulator
@pytest.mark.compiled
def test_fluid_step(trajectory):
    _, frames = trajectory
    for _, _, _, expected, result, _, _ in frames:
        _check(result, expected, slice(None))
    for name in ('pos', 'vel', 'cache_pair', 'cache_pos', 'generation'):
        assert_array_equal(getattr(frames[1][0], name), getattr(frames[0][4], name))


@pytest.mark.simulator
@pytest.mark.compiled
def test_boundary_motion(trajectory):
    _, frames = trajectory
    for _, _, frame, expected, result, status, _ in frames:
        errors = [close(getattr(result, name), getattr(expected, name)) for name in
                  ('boundary_pos', 'wall_center', 'wall_vel', 'wall_omega')]
        errors.append(close(status['sph_sample_velocity'], frame.output['boundary_vel']))


@pytest.mark.simulator
@pytest.mark.compiled
def test_reaction_source(trajectory):
    owner, frames = trajectory
    slots = np.arange(len(owner)), owner
    for _, _, frame, _, result, status, _ in frames:
        close(status['sph_sample_reaction'], frame.output['reaction'])
        close(result.reaction, frame.output['reaction'])
        close(status['sph_impulse'][slots], frame.body_impulse[:, 0])
        close(status['sph_angular_impulse'][slots], frame.body_angular[:, 0])
        assert_array_equal(status['sph_impulse'][np.arange(len(owner)), 1 - owner], 0.)
        assert np.linalg.norm(frame.body_impulse[0]) > 1e-4


@pytest.mark.simulator
@pytest.mark.compiled
def test_same_frame_projection(trajectory):
    owner, frames = trajectory
    moving = owner == 1
    for _, rigid, frame, _, _, _, after in frames:
        assert_array_equal(after['time'], frame.end)
        close(after['qvel'][moving, :3], frame.output['velocity'][moving, 0])
        close(after['qpos'][moving, :3], frame.output['xpos'][moving, 0])
        close(after['qpos'][moving, 3:], frame.output['xquat'][moving, 0])
        close(after['qvel'][moving, 5], frame.output['omega'][moving, 0, 2])
        close(after['qfrc_constraint'][moving, :3], frame.output['body_force'][moving, 0])
        close(after['qfrc_constraint'][moving, 5], frame.output['body_torque'][moving, 0, 2])
        assert_array_equal(after['qvel'][~moving], rigid['qvel'][~moving])
        assert_array_equal(after['qfrc_constraint'][~moving], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_momentum(trajectory):
    owner, frames = trajectory
    moving = owner == 1
    for entry, rigid, frame, _, result, _, after in frames:
        fluid = ((result.vel - entry.vel) * entry.mass[..., None]).sum(axis=1)
        rigid_change = 2 * (after['qvel'][:, :3] - rigid['qvel'][:, :3])
        errors = [close(fluid, -frame.body_impulse[:, 0])]
        errors.append(close((fluid + rigid_change)[moving], 0.))


@pytest.mark.simulator
@pytest.mark.compiled
def test_default(backend):
    device, _ = backend
    sim, *_ = scene(device, 1)
    sim.step()
    assert not step_extension.declarations(sim._model)
    assert not any('sph' in item['segment'] for item in launcher.last_run()['steps'])


@pytest.mark.simulator
@pytest.mark.compiled
def test_forward(backend):
    device, _ = backend
    sim, data, local, owner = scene(device, 1)
    coupled.enable(sim, CONFIG, data, boundary_local=local, wall_body_id=owner)
    saved = step_extension.read_state(sim)
    sim.forward()
    for name, value in step_extension.read_state(sim).items():
        assert_array_equal(value, saved[name])
    assert_array_equal(sim.read('time')['time'], 0.)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fault', ['dt', 'owner', 'support'])
def test_invalid(backend, fault):
    device, _ = backend
    sim, data, local, owner = scene(device, 7)
    if fault == 'owner':
        owner[-1] = 2
    else:
        getattr(data, fault)[-1] *= 2
    with pytest.raises(ValueError, match={'dt': 'timestep', 'owner': 'wall_body_id', 'support': 'support'}[fault]):
        coupled.enable(sim, CONFIG, data, boundary_local=local, wall_body_id=owner)
    assert not step_extension.declarations(sim._model)
