"""Resident Cartesian SPH and a free body, replayed from each public step entry."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.sim import Sim
from tests.support.cases import sph_rigid_sequence as sequence
from tests.support.cases.sph_exchange_reference import _rotation
from tests.sph.core.test_sph_step_state import initial
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

XML = '''<mujoco><option gravity="0 0 0" timestep="0.125"/>
<worldbody><body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="2 2 2"/>
</body></worldbody></mujoco>'''
CONFIG = coupled.Config(2, 1, nboundary=1, nwall=1, nboundary_pair=2, viscosity=.03125)
SCENES = dict(fixed=1, translation=128, rotation=128, crossing=128, empty=128, shared=7)
# the leaves of one resident step, in launch order; the keep leaves (one or more) follow the project leaf
LEAVES = ('sph_rigid_hold', 'sph_rigid_motion', 'sph_resident', 'sph_rigid_exchange', 'sph_rigid_project')
SEGMENTS = (*LEAVES, 'sph_rigid_keep')


def _scene(name, count, seed):
    rng = np.random.default_rng(seed)
    data = initial(CONFIG, count)
    data.dt[:] = .125
    data.mass[:] = rng.uniform(.9, 1.1, data.mass.shape)
    data.material_params[..., 1] = .125
    data.boundary_mass[:] = .5
    data.boundary_valid[:] = data.boundary_pair_valid[:] = True
    data.boundary_pair[:] = [[0, 0], [1, 0]]
    data.boundary_pair[1::2] = data.boundary_pair[1::2, ::-1]
    data.wall_id[:] = 0
    local = np.zeros_like(data.boundary_pos)
    local[..., 1] = .375
    owner = np.full_like(data.wall_id, int(name != 'fixed'))
    data.pos[:] = [[.25, .5, .125], [.625, .25, 0]]
    pose = np.zeros((count, 7), np.float32)
    pose[:, 3] = 1
    speed = np.zeros((count, 6), np.float32)
    if name == 'translation':
        speed[:, 0] = .5
    elif name == 'crossing':
        data.pos[:] = [[1.2, .375, 0], [-.8, .375, 0]]
        speed[:, 0] = 1.25
    elif name == 'empty':
        data.pos[..., 0] += 3
        speed[:, 5] = .5
    elif name in ('rotation', 'shared'):
        speed[:, 5] = -1
        if name == 'shared':
            speed[:, 0] = .25
    frames = [{}, {}, {}, {}]
    if name == 'shared':
        mask = data.boundary_pair_valid.copy()
        mask[:, 0] = False
        frames[1] = dict(sph_boundary_pair_valid=mask)
        frames[2] = dict(sph_boundary_pair_valid=data.boundary_pair_valid.copy())
    return data, dict(boundary_local=local, wall_body_id=owner), dict(qpos=pose, qvel=speed), frames


def _entry(entry):
    pose, speed = entry['qpos'], entry['qvel']
    count = len(pose)
    centers = np.zeros((count, 2, 3), float)
    velocities, spins = np.zeros_like(centers), np.zeros_like(centers)
    quats = np.zeros((count, 2, 4), float)
    quats[:, 0, 0] = 1
    quats[:, 1] = pose[:, 3:]
    centers[:, 1], velocities[:, 1] = pose[:, :3], speed[:, :3]
    spins[:, 1] = np.matvec(_rotation(quats[:, 1]), speed[:, 3:])
    fields = {name: entry['sph_' + name] for name in ('pos', 'vel', 'mass', 'valid', 'boundary_mass',
              'boundary_valid', 'wall_id', 'dt')}
    return dict(fields, xpos=centers, velocity=velocities, xquat=quats, omega=spins,
                body_mass=np.full((count, 2), 2.), inertia=np.broadcast_to(2 * np.eye(3), (count, 2, 3, 3)),
                fixed=np.broadcast_to([True, False], (count, 2)), boundary_local=entry['sph_local'],
                wall_body_id=entry['sph_owner'], pair=entry['sph_boundary_pair'],
                pair_valid=entry['sph_boundary_pair_valid'], smoothing_length=entry['sph_support'][0],
                reference_density=entry['sph_material_params'][0, 0, 0],
                pressure_coefficient=entry['sph_material_params'][0, 0, 1], viscosity=np.float32(CONFIG.viscosity))


def _reference(entry):
    before = _entry(entry)
    result = sequence.replay(before)
    inverse = _rotation(before['xquat'][:, 1]).swapaxes(-1, -2)
    load = np.column_stack((result['body_force'][:, 1], np.matvec(inverse, result['body_torque'][:, 1])))
    pose = np.column_stack((result['xpos'][:, 1], result['xquat'][:, 1]))
    speed = np.column_stack((result['velocity'][:, 1], np.matvec(inverse, result['omega'][:, 1])))
    expected = dict(qpos=pose, qvel=speed, time=entry['time'] + before['dt'], qfrc_constraint=load,
                    sph_degree=result['neighbors'].sum(axis=2, dtype=np.int32), sph_density=result['fluid_density'],
                    sph_pos=result['pos'], sph_vel=result['vel'], sph_boundary_pos=result['boundary_pos'],
                    sph_sample_velocity=result['boundary_vel'], sph_density_increment=result['boundary_density'],
                    sph_boundary_pressure_force=result['pressure_force'],
                    sph_boundary_viscous_force=result['viscosity_force'],
                    sph_sample_reaction=result['reaction'], sph_reaction=result['reaction'],
                    sph_impulse=result['body_impulse'], sph_angular_impulse=result['body_angular'])
    values = {name: value.astype(np.float32) if value.dtype.kind == 'f' else value for name, value in expected.items()}
    rules = {name: dict(kind='exact' if name in ('time', 'sph_degree') else 'float') for name in values}
    return values, rules


def cases(capability, seed):
    if capability != 'sph_rigid':
        raise ValueError(capability)
    for name, count in SCENES.items():
        data, options, inputs, frames = _scene(name, count, seed)
        sim = Sim(XML, nenv=count, device='trn')
        extension, values = coupled.prepare(sim, CONFIG, data, **options)
        del sim
        expected, _ = _reference(dict(values, **inputs, time=np.zeros(count, np.float32)))
        yield dict(capability=capability, name=name, nenv=count, inputs=inputs, source=XML, frames=frames,
                   segments=SEGMENTS, models={}, extensions=(extension,), initial=values, outputs=tuple(expected),
                   reference=_reference)


def _mixed_batch(count):
    data, options, inputs, frames = _scene('shared', count, 916)
    for index, name in enumerate(SCENES):
        rows = slice(index, None, len(SCENES))
        source, wall, rigid, _ = _scene(name, count, 916)
        data.pos[rows] = source.pos[rows]
        options['wall_body_id'][rows] = wall['wall_body_id'][rows]
        inputs['qvel'][rows] = rigid['qvel'][rows]
        if name != 'shared':
            frames[1]['sph_boundary_pair_valid'][rows] = True
    return data, options, inputs, frames


def _resident_step(sim):
    from neuron_sim.runtime import device as _device

    def forbidden(*args, **kwargs):
        raise AssertionError('step allocated or transferred a host tensor')

    _, session = _device._runtime()
    with ExitStack() as stack:
        for method in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer',
                       'allocate_tensor'):
            stack.enter_context(patch.object(type(session), method, forbidden))
        sim.step()
    report = sim.accounting()
    assert not report['host_segments'] and not report['host_copies']
    plan = launcher.last_run()
    assert plan['execution'] == 'chip' and plan['nstep'] == 1
    for step in plan['steps']:
        assert step['executed'] == 'chip' and not step['uploads'] and not step['bytes_in']
    solve, = [step for step in plan['steps'] if step['segment'].startswith('sph_rigid_step_')]
    launches = solve['launches']
    order = [(row['kernel'], row['nenv']) for row in launches if row['kernel'] != 'resident_splice']
    head = [(name, size) for name in LEAVES for size in (128, 1)]
    tail = order[len(head):]
    assert order[:len(head)] == head
    assert tail and tail == [('sph_rigid_keep', size) for _ in range(len(tail) // 2) for size in (128, 1)]
    for row in launches:
        assert row['executed'] == 'chip' and 0 < row['sbuf_peak'] <= 212984 and row['instructions']['DMA'] > 0
    return report


def _trajectory():
    count = 129
    data, options, inputs, frames = _mixed_batch(count)
    sim = Sim(XML, nenv=count, device='trn')
    coupled.enable(sim, CONFIG, data, **options)
    sim.write(**inputs)
    sim.step()
    sim.reset()
    sim.write(**inputs)
    history = []
    fields = ('qpos', 'qvel', 'time', 'sph_pos', 'sph_vel', 'sph_mass', 'sph_valid', 'sph_boundary_mass',
              'sph_boundary_valid', 'sph_wall_id', 'sph_dt', 'sph_local', 'sph_owner', 'sph_boundary_pair',
              'sph_boundary_pair_valid', 'sph_support', 'sph_material_params')
    drift = 0.
    for _index, frame in enumerate(frames):
        sim.write(**frame)
        entry = sim.read(*fields)
        if history:
            for name in history[-1][1].keys() & entry.keys():
                np.testing.assert_array_equal(entry[name], history[-1][1][name])
        else:
            independent = _entry(entry)
        independent['pair_valid'] = entry['sph_boundary_pair_valid']
        free = sequence.replay(independent)
        independent.update({name: free[name] for name in sequence.STATE})
        expected, rules = _reference(entry)
        public = sim.accounting()['totals']
        step = _resident_step(sim)
        actual = sim.read(*expected)
        after = sim.accounting()['totals']
        assert public['bytes_out'] and after['bytes_out'] and not step['totals']['bytes_out']
        for name, target in (('sph_pos', free['pos']), ('sph_vel', free['vel']), ('qpos', np.column_stack((
                free['xpos'][:, 1], free['xquat'][:, 1])))):
            drift = max(drift, np.max(abs(actual[name] - target) / (extension_case_runner.EPS * (1 + abs(target)))))
        history.append((entry, actual, expected, rules))
    return history


def _check_scene(trajectory, scene):
    rows = slice(list(SCENES).index(scene), None, len(SCENES))
    contacts = []
    for entry, actual, expected, rules in trajectory:
        got = {name: value[rows] for name, value in actual.items()}
        want = {name: value[rows] for name, value in expected.items()}
        extension_case_runner.compare(got, want, rules, len(got['qvel']))
        inside = sequence.replay(_entry(entry))['inside'][rows, :, 0]
        np.testing.assert_array_equal(got['sph_density_increment'] > 0, inside)
        contacts.append(inside)
        for name in ('sph_impulse', 'sph_angular_impulse'):
            active = np.linalg.norm(want[name], axis=-1) > extension_case_runner.EPS
            assert np.all(np.vecdot(got[name], want[name])[active] > 0)
            np.testing.assert_array_equal(got[name][~inside.any(axis=1)], 0)
        if scene in ('fixed', 'empty'):
            np.testing.assert_array_equal(got['qfrc_constraint'], 0)
            np.testing.assert_array_equal(got['qvel'], entry['qvel'][rows])
    if scene == 'crossing':
        assert (contacts[0] & ~contacts[-1]).all(axis=0).any() and (~contacts[0] & contacts[-1]).all(axis=0).any()
    elif scene == 'shared':
        assert contacts[0].all() and (contacts[1].sum(axis=1) == 1).all() and contacts[2].all()
    elif scene == 'empty':
        assert not np.any(contacts)


def _reject_fault(trajectory, fault):
    entry, actual, expected, rules = trajectory[1]
    changed = actual.copy()
    if fault == 'missing':
        changed['sph_impulse'] = np.zeros_like(actual['sph_impulse'])
    elif fault == 'stale':
        changed['sph_boundary_pos'] = trajectory[0][1]['sph_boundary_pos']
    elif fault == 'twice':
        changed['qvel'] = actual['qvel'] + (actual['qvel'] - entry['qvel'])
    else:
        changed['sph_angular_impulse'] = -actual['sph_angular_impulse']
    with pytest.raises(ValueError, match='error/bound'):
        extension_case_runner.compare(changed, expected, rules, len(entry['time']))


def test_public_tail_and_faults():
    trajectory = _trajectory()
    for scene in SCENES:
        _check_scene(trajectory, scene)
    for fault in ('missing', 'stale', 'twice', 'reversed'):
        _reject_fault(trajectory, fault)


@pytest.mark.parametrize('how', ['particle', 'body'])
def test_diverged_row_is_held(how):
    """On trainium the resident program holds a row with a NaN particle or body velocity as cpu does: it keeps its
    SPH state and wall ports, shows zero samples and impulses, puts no load on its bodies, and the other rows step
    as in a clean run (the host test, run on the chip)."""
    from tests.coupling.sph_rigid import test_sph_rigid_diverged as host

    host.test_diverged_row_is_held('trn', how)
