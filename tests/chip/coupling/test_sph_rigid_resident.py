"""Two resident exchanges on one free COM; only the public Euler stage advances it."""

from dataclasses import replace
from functools import cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, plan
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.types import Binding
from tests.support.cases import mpm_sph as replay
from tests.coupling.sph_rigid import test_particle_wall_shared_body_step as shared
from tests.sph.core.test_sph_step_state import initial
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

CONFIG = step_sph.Config(3, 3, nboundary=1, nwall=1, nboundary_pair=3, viscosity=replay.MATERIAL['viscosity'])
XML = shared.XML.replace('pos="1 1 2"', 'pos="2 2 2"')
SEGMENT = 'mpm_sph_rigid'


def _adapter(name, inputs, emit):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(1)
    tiles = [context.temp(1, width) for width in inputs.values()]
    outputs = emit(context, *tiles)
    indices = tuple(tile.slot for tile in outputs.values())
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    count = len(inputs)
    context.instructions['DMA'] = count + len(indices)

    @nki.jit
    def kernel(first, second, third=None, fourth=None, fifth=None, sixth=None):
        sources = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        values = []
        for index in indices:
            value = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[index])
            values.append(value)
        return tuple(values)

    return _conv.Kernel(name, tuple(inputs), tuple(outputs), 1, context.instructions, context.slot_bytes,
                        kernel, shapes[:count], (np.float32,) * count)


def _snapshot(context, pose, speed):
    from neuron_sim.primitives.vector_math import kernel as _math

    quat = context.binary('copy', pose.cols(3, 4))
    return dict(center=context.binary('copy', pose.cols(0, 3)), orientation=quat,
                linear=context.binary('copy', speed.cols(0, 3)),
                spin=_math.emit_rotate(context, speed.cols(3, 3), quat))


def _settle(context, linear, moment, force, torque, quat, smooth):
    """Free joint at COM: mass 2, spherical unit inertia, angular DOFs in the body frame."""
    from neuron_sim.primitives.vector_math import kernel as _math

    impulse = context.binary('scale', force, replay.DT)
    angular = context.binary('scale', torque, replay.DT)
    total = context.binary('add', linear, impulse)
    combined = context.binary('add', moment, angular)
    local = _math.emit_rotate(context, combined, _math.emit_quat_inv(context, quat))
    load = context.temp(1, 6)
    context.issue('scale', load.cols(0, 3), total, 1 / replay.DT)
    context.issue('scale', load.cols(3, 3), local, 1 / replay.DT)
    acceleration = context.binary('copy', load)
    context.issue('scale', acceleration.cols(0, 3), load.cols(0, 3), .5)
    context.issue('add', acceleration, acceleration, smooth)
    return dict(sph_impulse=impulse, sph_angular=angular, body_impulse=total, angular_impulse=combined,
                qfrc_constraint=load, qacc=acceleration)


@cache
def _program():
    from neuron_sim.coupling.exchange.coupling_point_motion import kernel as coupling_point_motion
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident
    from neuron_sim.sph.core import sph_resident
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident
    from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor

    VECTOR = Tensor((1, 3))
    QUAT = Tensor((1, 4))
    BASE = dict(qpos=Tensor((7,)), qvel=Tensor((6,)), qacc_smooth=Tensor((6,)),
                qacc=Tensor((6,)), qfrc_constraint=Tensor((6,)))
    inputs, values, outputs, stages = {}, {}, {}, []

    def add(name, target, reads, writes, links, publish):
        sources = {key: links.get(key, key) for key in reads}
        for key, local in sources.items():
            if local not in values:
                assert inputs.setdefault(local, reads[key]) == reads[key]
        destinations = {key: name + '_' + key for key in writes}
        values.update({local: writes[key] for key, local in destinations.items()})
        outputs.update({field: destinations[key] for key, field in publish.items()})
        if isinstance(target, Plan):
            stages.append(Stage(name, target, sources, destinations,
                                model=replay._grid_model() if name == 'grid' else None))
        else:
            def ports(mapping):
                return {'port_' + key: value for key, value in mapping.items()}
            leaf = replace(target, input_names=tuple(ports(sources)), output_names=tuple(ports(destinations)))
            stages.append(Stage(name, leaf, ports(sources), ports(destinations), auxiliary=ports(reads | writes)))

    snapshot = _adapter('shared_motion', dict(qpos=7, qvel=6), _snapshot)
    add('entry', snapshot, {key: BASE[key] for key in snapshot.reads},
        dict(center=VECTOR, orientation=QUAT, linear=VECTOR, spin=VECTOR), {}, {})
    motion = coupling_point_motion.build((1, 1))
    mask = Tensor((1,), np.int32)
    for family, active in [('mpm', 'enabled'), ('sph', 'sph_boundary_valid')]:
        add(family, motion, dict(xpos=VECTOR, xquat=QUAT, body_ipos=VECTOR, body_velocity=VECTOR,
                                 omega=VECTOR, body_id=mask, local_anchor=VECTOR, valid=mask, active=mask),
            dict(point_position=VECTOR, point_velocity=VECTOR, point_valid=Tensor((1,))),
            dict(xpos='entry_center', xquat='entry_orientation', body_velocity='entry_linear', omega='entry_spin',
                 body_id='rigid_id', local_anchor=family + '_anchor', active=active),
            dict(point_position=family + '_point', point_velocity=family + '_speed'))

    grid = mpm_rigid_resident.build(replay._grid_model())
    grid_fields = ('particle_position', 'particle_velocity', 'grid_mass', 'grid_momentum', 'grid_version',
                   'response_version', 'particle_version', 'impulse', 'wall_velocity', 'reaction')
    add('grid', grid, grid.inputs, {key: grid.values[value] for key, value in grid.outputs.items()},
        dict(rigid_xpos='entry_center', rigid_xquat='entry_orientation', body_velocity='entry_linear',
             omega='entry_spin', point='mpm_point_position'),
        dict({key: key for key in grid_fields}, body_impulse='mpm_impulse', angular_impulse='mpm_angular'))

    fluid = sph_resident.build(CONFIG)
    leaf, = fluid.steps
    add('fluid', leaf.kernel, {key: fluid.specs[value] for key, value in leaf.inputs.items()},
        {key: fluid.specs[value] for key, value in leaf.outputs.items()},
        dict(sph_boundary_pos='sph_point_position', sph_wall_center='entry_center', sph_wall_vel='entry_linear',
             sph_wall_omega='entry_spin'),
        {key: key for key in leaf.outputs if key in leaf.inputs or key in (
            'sph_boundary_density', 'sph_reaction', 'sph_torque', 'sph_count', 'sph_overflow', 'sph_force')})
    wall = sph_rigid_resident.build(3, 1, 1, 1, 3)
    links = {key: 'sph_' + key for key in wall.inputs}
    links.update(xpos='entry_center', xquat='entry_orientation', velocity='entry_linear', omega='entry_spin',
                 body_mass='body_mass', inertia='inertia', fixed='fixed', boundary_local='sph_anchor',
                 fluid_density='fluid_sph_density', wall_body_id='rigid_id', smoothing_length='sph_support',
                 pair='sph_boundary_pair', pair_valid='sph_boundary_pair_valid')
    add('wall', wall, wall.inputs, {key: wall.values[value] for key, value in wall.outputs.items()}, links,
        {key: 'wall_' + key for key in ('boundary_pos', 'boundary_vel', 'density', 'force',
                                        'body_force', 'body_torque')})
    merge = _adapter('shared_settlement', dict(grid_body_impulse=3, grid_angular_impulse=3, wall_body_force=3,
                                                wall_body_torque=3, entry_orientation=4, qacc_smooth=6), _settle)
    add('commit', merge, {key: BASE.get(key, values.get(key)) for key in merge.reads},
        {key: BASE.get(key, VECTOR) for key in merge.writes}, {}, {key: key for key in merge.writes})
    return Plan(inputs, values, tuple(stages), outputs)


def _resident(model, G=1):
    assert G == 1 and model.nv == 6 and model.opt.timestep == replay.DT
    np.testing.assert_array_equal(model.body_mass[1:], [2])
    np.testing.assert_array_equal(model.body_inertia[1:], [[1, 1, 1]])
    return _program()


def _unsupported(*args, **kwargs):
    raise NotImplementedError('resident Trainium plan only')


def _extension():
    from neuron_sim.runtime.resident_plan import Tensor

    BASE = dict(qpos=Tensor((7,)), qvel=Tensor((6,)), qacc_smooth=Tensor((6,)),
                qacc=Tensor((6,)), qfrc_constraint=Tensor((6,)))
    root = _program()
    fields = root.inputs | {key: root.values[value] for key, value in root.outputs.items()}
    state = tuple(layout.FieldSpec(key, spec.shape, 'real' if spec.dtype.kind == 'f' else 'int', 'solve', key)
                  for key, spec in fields.items() if key not in BASE)
    binding = Binding(SEGMENT, tuple(root.inputs), tuple(root.outputs))
    implementation = plan.Implementation(binding, _unsupported, _unsupported, _resident)
    return plan.StepExtension(binding, 'solve', state, implementation=implementation)


def _scene(count, seed):
    from neuron_sim.runtime.resident_plan import Tensor

    BASE = dict(qpos=Tensor((7,)), qvel=Tensor((6,)), qacc_smooth=Tensor((6,)),
                qacc=Tensor((6,)), qfrc_constraint=Tensor((6,)))
    state = replay.initialize(count, seed)
    state['body_mass'][:] = 2
    state['inertia'][:] = np.eye(3)
    state['velocity'][:, 0, 0] += np.arange(count) % 13 / 1024
    state['pos'][:, 1:, 1] += 2
    state['pos'][:, 1:, 0] = [2., 2.8]
    state['vel'][:, 1:, 0] = [.25, -.25]
    inputs = dict(qpos=np.hstack((state['xpos'][:, 0], state['xquat'][:, 0])),
                  qvel=np.hstack((state['velocity'][:, 0], state['omega'][:, 0])))
    water = initial(CONFIG, count)
    water.dt[:] = replay.DT
    water.pos[:] = state['pos']
    water.vel[:] = state['vel']
    water.material_params[..., 1] = replay.MATERIAL['pressure_coefficient']
    water.wall_id[:] = 0
    water.boundary_pair[..., 0] = np.arange(CONFIG.nparticle)
    water.boundary_pair[..., 1] = 0
    grid = replay.mpm.create(replay._grid_model(), count, np.float32)
    grid.dt[:] = replay.DT
    grid.grid_spacing[:] = grid.particle_valid[:] = grid.particle_mass[:] = 1
    grid.boundary_node[:] = 62
    grid.boundary_id[:] = grid.boundary_body_id[:] = 0
    grid.normal[:] = [1, 0, 0]
    grid.distance[:] = .25
    values = {}
    for key, spec in _program().inputs.items():
        if key in BASE:
            continue
        value = values[key] = np.zeros((count, *spec.shape), spec.dtype)
        if key in state:
            value[:] = state[key]
        elif key.startswith('sph_') and hasattr(water, key[4:]):
            value[:] = step_sph._encode(key[4:], getattr(water, key[4:]))
        elif hasattr(grid, key):
            value[:] = getattr(grid, key)
    values['env_id'][:] = np.arange(count)
    values['valid'][:] = 1
    values['mpm_anchor'][:] = [0, .25, 0]
    values['sph_anchor'][:] = [0, -.25, 0]
    for name in ('reference_density', 'pressure_coefficient', 'viscosity'):
        values['sph_' + name][:] = replay.MATERIAL[name]
    frames = []
    for index, (solid, fluid) in enumerate(replay.SCHEDULE):
        frames.append({key: np.full_like(values[key], value) for key, value in dict(
            contact_version=index + 1, enabled=solid, sph_boundary_valid=fluid, sph_boundary_mass=fluid,
            sph_boundary_pair_valid=fluid).items()})
    return inputs, values, frames


def _reference(entry):
    pose, speed = entry['qpos'], entry['qvel']
    rotation = shared._rotation(pose[:, 3:].astype(float)).astype(np.float32)
    version = entry['particle_version']
    for name in ('grid_version', 'response_version'):
        np.testing.assert_array_equal(entry[name], version)
    np.testing.assert_array_equal(entry['contact_version'], version + 1)
    np.testing.assert_array_equal(entry['time'], version * replay.DT)
    state = dict(xpos=pose[:, None, :3], xquat=pose[:, None, 3:], velocity=speed[:, None, :3],
                 omega=np.matvec(rotation, speed[:, 3:])[:, None], version=version,
                 body_mass=entry['body_mass'], inertia=entry['inertia'], pos=entry['sph_pos'], vel=entry['sph_vel'],
                 particle_position=entry['particle_position'], particle_velocity=entry['particle_velocity'],
                 mpm_active=entry['enabled'].astype(bool), sph_active=entry['sph_boundary_valid'].astype(bool))
    expected, rules = replay.reference(state)
    aliases = dict(grid_mass='mpm_mass', grid_momentum='mpm_momentum', impulse='mpm_grid_impulse',
                   reaction='mpm_impulse', mpm_speed='mpm_wall_velocity', wall_velocity='mpm_wall_velocity',
                   sph_speed='sph_wall_velocity', wall_boundary_pos='sph_point', wall_boundary_vel='sph_wall_velocity',
                   wall_density='sph_density', sph_boundary_density='sph_density', wall_force='sph_force',
                   sph_force='sph_internal', sph_pos='pos', sph_vel='vel', grid_version='version',
                   response_version='version', particle_version='version')
    result = {name: expected[source] for name, source in aliases.items()}
    for name in ('particle_position', 'particle_velocity', 'mpm_point', 'sph_point', 'mpm_impulse', 'sph_impulse',
                 'mpm_angular', 'sph_angular', 'body_impulse', 'angular_impulse'):
        result[name] = expected[name]
    for name in ('wall_body_force', 'sph_reaction', 'wall_body_torque', 'sph_torque'):
        result[name] = expected['sph_angular' if 'torque' in name else 'sph_impulse'] / replay.DT
    count = expected['sph_neighbors'].sum((1, 2)) // 2
    result['sph_count'] = step_sph._encode('count', count)
    result['sph_overflow'] = (count > CONFIG.capacity).astype(np.int32)
    local = np.matvec(rotation.transpose(0, 2, 1), expected['angular_impulse'][:, 0])
    load = np.hstack((expected['body_impulse'][:, 0], local)) / replay.DT
    acceleration = load.copy()
    acceleration[:, :3] *= .5
    result.update(qfrc_constraint=load, qacc=acceleration, time=entry['time'] + replay.DT,
                  qpos=np.hstack((expected['xpos'][:, 0], expected['xquat'][:, 0])),
                  qvel=speed + replay.DT * acceleration)
    criteria = {key: rules.get(key, dict(kind='float' if value.dtype.kind == 'f' else 'exact'))
                for key, value in result.items()}
    rows = np.arange(len(version))
    node = entry['boundary_node'][:, 0]
    before = expected['mpm_momentum'][rows, node] * state['mpm_active']
    after = before + expected['mpm_grid_impulse'][rows, node]
    arm = expected['mpm_point'][:, 0] - pose[:, :3]

    def project(impulse, moment):
        return np.hstack((impulse, np.matvec(rotation.transpose(0, 2, 1), moment))) / replay.DT

    terms = [project(before, np.cross(arm, before)), project(-after, np.cross(arm, -after)),
             project(expected['sph_impulse'][:, 0], expected['sph_angular'][:, 0])]
    criteria['qfrc_constraint'] = dict(kind='sum', rounds=1, terms=terms)
    criteria['qacc'] = dict(kind='sum', rounds=1, terms=np.asarray(terms) / [2, 2, 2, 1, 1, 1])
    return result, criteria


REQUIRED = (SEGMENT, 'shared_motion', 'coupling_point_motion', 'mpm_rigid_rebuild', 'mpm_rigid_exchange',
            'mpm_rigid_gather', 'sph_resident', 'sph_rigid_exchange', 'shared_settlement')


def _case(count, seed):
    inputs, values, frames = _scene(count, seed)
    outputs, _ = _reference(dict(values, **inputs, time=np.zeros(count, np.float32)) | frames[0])
    return dict(capability=SEGMENT, name='shared_free_body', source=XML, nenv=count, extensions=(_extension(),),
                initial=values, inputs=inputs, frames=frames, segments=REQUIRED, models={}, outputs=tuple(outputs),
                reference=_reference)


def cases(capability, seed):
    if capability != SEGMENT:
        raise ValueError(capability)
    yield _case(128, seed)


def _trace(sample, count):
    extension_case_runner.check_step(sample, count, REQUIRED)
    assert sample['accounting']['host_copies'] == 0
    steps = sample['plan']['steps']
    assert [step['segment'] for step in steps[-3:]] == [SEGMENT, 'check_state', 'integrate_euler']
    assert sum(step['segment'] == 'integrate_euler' for step in steps) == 1
    joint, = (step for step in steps if step['segment'] == SEGMENT)
    assert [kernel for _, kernel in joint['resident_leaves']] == [
        'shared_motion', 'coupling_point_motion', 'coupling_point_motion', 'mpm_rigid_rebuild',
        'mpm_rigid_exchange', 'mpm_rigid_gather', 'sph_resident', 'sph_rigid_exchange', 'shared_settlement']


@pytest.fixture(scope='module')
def trajectory():
    count = 129
    case = _case(count, 13)
    previous = {}
    sim, allocations = extension_case_runner.warm_up(case, snapshot=previous)
    assert min(allocations.values()) > 0
    sim.reset()
    sim.write(**case['inputs'])
    records = []
    worst = 0.
    for frame in case['frames']:
        sim.write(**frame)
        entry = sim.read(*previous)
        for name, value in (previous | frame).items():
            assert entry[name].tobytes() == value.tobytes(), name
        expected, rules = _reference(entry)
        sample = extension_case_runner.measure(sim, count, REQUIRED)
        _trace(sample, count)
        actual = sim.read(*case['outputs'])
        checks = extension_case_runner.compare(actual, expected, rules, count)
        worst = max(worst, max(item.get('max_ratio', 0) for item in checks.values()))
        records.append((entry, actual))
        previous = sim.read(*previous)
    return records


def test_sources(trajectory):
    for (solid, fluid), (entry, actual) in zip(replay.SCHEDULE, trajectory, strict=True):
        for active, family in ((solid, 'mpm'), (fluid, 'sph')):
            for suffix in ('impulse', 'angular', 'point', 'speed'):
                value = actual[family + '_' + suffix]
                assert np.any(value) == active
                if not active:
                    np.testing.assert_array_equal(value, 0)
        if solid and fluid:
            grid, water = (actual[key][:, 0, 0] for key in ('mpm_impulse', 'sph_impulse'))
            inside = 2 - actual['mpm_point'][:, 0, 0] <= entry['distance'][:, 0]
            np.testing.assert_array_equal(grid != 0, inside)
            if np.all(inside):
                assert np.any(grid * water > 0)
            opposite = grid * water < 0
            assert opposite.any()
            net = actual['body_impulse'][opposite, 0, 0]
            assert np.all((0 < abs(net)) & (abs(net) < abs(grid[opposite])))
    assert np.any(trajectory[0][1]['mpm_impulse'][:, 0, 0] * trajectory[0][1]['sph_impulse'][:, 0, 0] > 0)
    assert np.any(trajectory[-1][1]['mpm_impulse'][:, 0, 0] == 0)


def test_momentum_and_projection(trajectory):
    for entry, actual in trajectory:
        for name, family in [('particle_velocity', 'mpm'), ('sph_vel', 'sph')]:
            change = actual[name].astype(float) - entry[name]
            shared.fluid.close(change.sum(axis=1), -actual[family + '_impulse'][:, 0])
            arm = actual[family + '_point'] - entry['qpos'][:, None, :3]
            shared.fluid.close(actual[family + '_angular'], np.cross(arm, actual[family + '_impulse']))
        rotation = shared._rotation(entry['qpos'][:, 3:].astype(float))
        moment = actual['mpm_angular'] + actual['sph_angular']
        linear = actual['mpm_impulse'] + actual['sph_impulse']
        load = np.hstack((linear[:, 0], np.einsum('eji,ej->ei', rotation, moment[:, 0]))) / replay.DT
        shared.fluid.close(actual['qfrc_constraint'], load)
        shared.fluid.close(actual['qacc'], load / [2, 2, 2, 1, 1, 1])


def test_single_euler(trajectory):
    for entry, actual in trajectory:
        velocity = entry['qvel'].astype(float) + replay.DT * actual['qacc']
        shared.fluid.close(actual['qvel'], velocity)
        pose = entry['qpos'].astype(float)
        pose[:, :3] += replay.DT * velocity[:, :3]
        for quat, spin in zip(pose[:, 3:], velocity[:, 3:], strict=True):
            mujoco.mju_quatIntegrate(quat, spin, replay.DT)
        shared.fluid.close(actual['qpos'], pose)
        np.testing.assert_array_equal(actual['time'], entry['time'] + replay.DT)


@pytest.mark.parametrize('fault,field', [('swap', 'mpm_impulse'), ('omit_moment', 'angular_impulse'),
                                         ('twice', 'qvel'), ('stale', 'grid_mass'), ('lag', 'sph_speed')])
def test_reject_fault(trajectory, fault, field):
    entry, measured = trajectory[1]
    actual = measured.copy()
    if fault == 'swap':
        for suffix in ('impulse', 'angular'):
            solid, fluid = 'mpm_' + suffix, 'sph_' + suffix
            actual[solid], actual[fluid] = actual[fluid], actual[solid]
    elif fault == 'omit_moment':
        actual[field] = actual['mpm_angular']
    elif fault == 'twice':
        actual[field] = measured[field] + replay.DT * measured['qacc']
    else:
        actual[field] = trajectory[0][1][field]
    with pytest.raises(ValueError, match=field):
        extension_case_runner.compare(actual, *_reference(entry), len(entry['time']))
