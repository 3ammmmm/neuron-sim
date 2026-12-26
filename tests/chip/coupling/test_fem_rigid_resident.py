"""Resident FEM windows and a single public hinge settlement per physical step."""

from dataclasses import replace
from functools import partial
from types import ModuleType

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.coupling.fem_rigid import fem_rigid_ports, fem_rigid_step
from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.runtime.step_extension import StepExtension
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.ops import registry
from neuron_sim.types import Binding, Model, Option
from tests.support.cases import fem_substeps as windows
from tests.support.cases.fem_cycle_reference import forces
from tests.coupling.fem_rigid.test_fem_rigid_substep_accounting_step import SOFT, _check
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

CAPABILITY = 'fem_substep_rigid'
DT = 8 * windows.TICK
XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/>
<worldbody><body pos=".125 -.25 .125" quat=".5 .5 .5 .5">
<joint name="pivot" type="hinge" axis="0 1 0"/>
<inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/></body></worldbody>
<actuator><motor joint="pivot"/></actuator></mujoco>'''
TRACE = {'exchange': (*windows.EXCHANGE, 'active_id'), 'material': ('strain', 'internal_force'),
         'commit': (*fem.MOTION, 'total_force', 'node_impulse', 'node_reaction_impulse',
                    'body_impulse', 'angular_impulse')}
LEAVES = ('fem_rigid_exchange', 'fem_step_entry', 'fem_rigid_commit')
RIGID = ('qpos', 'qvel', 'qacc', 'time')


def _motion():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    @nki.jit
    def split(cvel):
        omega = nl.ndarray((128, 1, 2, 3), nl.float32, buffer=nl.shared_hbm)
        velocity = nl.ndarray((128, 1, 2, 3), nl.float32, buffer=nl.shared_hbm)
        tile = nl.ndarray((128, 1, 2, 6), nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=cvel)
        nisa.dma_copy(dst=omega, src=tile[:, :, :, :3])
        nisa.dma_copy(dst=velocity, src=tile[:, :, :, 3:])
        return omega, velocity

    return _conv.Kernel('fem_com_motion', ('cvel',), ('omega', 'body_velocity'), 1,
                        {'DMA': 3}, 12 * 4, split, ((128, 1, 2, 6),))


def _material(schedule, count):
    from neuron_sim.coupling.fem_rigid import fem_rigid_resident

    source = schedule.model
    ids = np.arange(source.ntet)
    arrays = dict(reference=schedule.reference, tets=source.tets, node_id=source.node_id,
                  source_id=source.node_id, element_id=source.element_id, material_index=ids,
                  material_key=ids, material_id=ids, plastic=np.zeros(len(ids), bool),
                  parameters=np.ones((len(ids), 5), np.float32),
                  **dict(zip(fem.ELASTIC, schedule.material[:-1], strict=True)))
    mesh = Model(Option(), dict(nnode=source.nnode, ntet=source.ntet, nmaterial=len(ids)), arrays, {}, np.float32)
    declaration = replace(source, sizes=dict(source.sizes, nbody=2),
                          arrays=dict(source.arrays, body_id=source.body_id + 1))
    links = fem_rigid_ports.bind(declaration, mesh, [0, 1], [0, 1])
    return fem_rigid_resident.build(mesh, links, count)


def _plan(model, material, G=1):
    from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as coupling_generalized_load
    from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor

    inputs, values = dict(material.inputs), dict(material.values)
    outputs = {}
    for name in ('omega', 'body_velocity'):
        values[name] = inputs.pop(name)
    inputs.pop('xpos')
    inputs.update(cvel='cvel', xipos='xipos', cdof='cdof', subtree_com='subtree_com', qfrc_actuator='qfrc_actuator')
    steps = [Stage('snapshot', _motion(), {'cvel': 'cvel'}, {'omega': 'omega', 'body_velocity': 'body_velocity'},
                   model, {name: values[name] for name in ('omega', 'body_velocity')})]
    stiffness = inputs.pop('stiffness')
    for stage in material.steps:
        kind, index = stage.name.split('_')
        if kind == 'exchange':
            key = f'stiffness_{index}'
            inputs[key] = stiffness
            stage = replace(stage, inputs=dict(stage.inputs, xpos='xipos', stiffness=key))
        steps.append(stage)
        for field in TRACE[kind]:
            target = stage.outputs[field]
            outputs[field if target == material.outputs[field] else target] = target

    projection = coupling_generalized_load.build(model, G=G)
    slots = Tensor((model.nbody,), np.int32)
    inputs.update(slot_id=slots, slot_valid=slots, kinematic=slots, interval=Tensor((1,)))
    reads = dict(cdof='cdof', subtree_com='subtree_com', body_id='slot_id', source_id='slot_id',
                 linear_impulse=outputs['body_impulse'], angular_impulse=outputs['angular_impulse'],
                 reference_point='xipos', dt='interval', valid='slot_valid', fixed='body_fixed', kinematic='kinematic')
    writes = {name: name for name in projection.writes}
    values.update(dict.fromkeys(projection.writes, slots), qfrc_coupling=Tensor((model.nv,)),
                  dof_valid=Tensor((model.nv,), np.int32), drive=Tensor((model.nv,)))
    specs = inputs | values
    extra = {port: specs[key] for port, key in (reads | writes).items() if port not in layout.table(model)}
    steps.append(Stage('project', projection, reads, writes, model, extra))
    steps.append(Stage('drive', fem_rigid_step._adder(model.nv, G), {'left': 'qfrc_actuator', 'right': 'qfrc_coupling'},
                       {'total': 'drive'}, model, dict.fromkeys(('left', 'right', 'total'), values['drive'])))
    outputs.update(qfrc_coupling='qfrc_coupling', qfrc_actuator='drive')
    return Plan(inputs, values, tuple(steps), outputs,
                {key: slot for key, slot in material.workspace.items() if key not in outputs.values()})


def _extension(schedule, count):
    from neuron_sim.runtime.resident_plan import Tensor

    name = f'{CAPABILITY}_{count}'
    material = _material(schedule, count)
    plan = _plan(loader.put_model(loader.compile_source(XML)), material)
    binding = Binding(name, tuple(plan.inputs), tuple(plan.outputs))
    fields = {key: spec for key, spec in plan.inputs.items() if isinstance(spec, Tensor) and key != 'xquat'}
    fields.update({key: plan.values[value] for key, value in plan.outputs.items() if key != 'qfrc_actuator'})
    state = tuple(layout.FieldSpec(key, spec.shape, 'real' if spec.dtype == np.float32 else 'int', 'fem', key)
                  for key, spec in fields.items())
    module = ModuleType(ops.label(name, 'kernel'))
    module.BINDING = binding
    module.build_resident = partial(_plan, material=material)
    if ops.provide(name, 'kernel', module).BINDING != binding:
        raise ValueError('conflicting FEM window binding')
    return StepExtension(binding, 'post_actuation', state, exclusive='fem')


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError(capability)
    yield from _cases(seed, zip((1, 7), windows.PARTITIONS, strict=True))


def _cases(seed, configurations):
    for nenv, partition in configurations:
        schedule = windows.schedule(nenv, partition, seed)
        count = len(partition)
        extension = _extension(schedule, count)
        start = schedule.initial
        initial = dict(position=start.position, velocity=start.velocity, fixed=start.fixed.astype(np.int32),
                       damping=start.damping, density=np.tile(schedule.material[-1], (nenv, 1)),
                       valid=np.ones((nenv, 2), np.int32), interval=np.full((nenv, 1), DT, np.float32),
                       body_fixed=np.tile(np.array([1, 0], np.int32), (nenv, 1)),
                       slot_id=np.tile(np.arange(2, dtype=np.int32), (nenv, 1)),
                       slot_valid=np.ones((nenv, 2), np.int32))
        for index, ticks in enumerate(partition):
            initial[f'dt_{index}'] = np.full(start.fixed.shape, ticks * windows.TICK, np.float32)
        frames = []
        for steps, drive in zip(schedule.windows, (.125, -.0625, 0.), strict=True):
            frame = dict(ctrl=np.full((nenv, 1), drive, np.float32))
            for index, step in enumerate(steps):
                frame[f'active_{index}'] = step.active.astype(np.int32)
                frame[f'stiffness_{index}'] = step.stiffness
            frames.append(frame)
        lane = np.arange(nenv, dtype=np.float32)[:, None]
        yield dict(capability=CAPABILITY, name=f'window_{nenv}_{count}', source=XML, nenv=nenv,
                   inputs=dict(qpos=lane / 1024 + .0625, qvel=.25 - lane / 512), initial=initial, frames=frames,
                   extensions=(extension,), segments=[extension.binding.segment, *LEAVES, 'fem_com_motion',
                                                      'coupling_generalized_load', 'fem_rigid_add'], models={},
                   outputs=(*extension.binding.writes, *RIGID), reference=partial(_reference, schedule))


def _reference(schedule, entry):
    frame = int(entry['time'][0] / DT)
    steps = schedule.windows[frame]
    np.testing.assert_array_equal(entry['time'], steps[0].start)
    np.testing.assert_array_equal(entry['interval'], DT)
    np.testing.assert_array_equal(entry['density'], np.broadcast_to(schedule.material[-1], entry['density'].shape))
    np.testing.assert_array_equal(entry['valid'], 1)
    np.testing.assert_array_equal(entry['acceleration'], 0)
    angle = entry['qpos'].astype(float)
    cosine, sine = np.cos(angle), np.sin(angle)
    local = schedule.model.local_anchor.astype(float)
    rotated = np.broadcast_to(local, (len(angle), *local.shape)).copy()
    rotated[..., 0] = cosine * local[:, 0] + sine * local[:, 2]
    rotated[..., 2] = cosine * local[:, 2] - sine * local[:, 0]
    model = replace(schedule.model, arrays=dict(schedule.model.arrays, local_anchor=rotated), dtype=np.float64)
    omega = np.zeros_like(schedule.initial.omega, dtype=float)
    omega[:, :, 2] = entry['qvel']
    state = schedule.initial.replace(omega=omega.astype(np.float32), body_velocity=np.zeros_like(omega, np.float32),
                                     damping=entry['damping'], fixed=entry['fixed'].astype(bool))
    replay = schedule._replace(model=model, initial=state)
    mesh, valid = windows._mesh(replay)
    position, velocity = (entry[name].astype(float) for name in fem.MOTION)
    expected, samples = {}, []
    nodal = np.zeros_like(position)
    for index, step in enumerate(steps):
        duration = step.stop - step.start
        np.testing.assert_array_equal(entry[f'dt_{index}'], duration)
        np.testing.assert_array_equal(entry[f'active_{index}'], step.active)
        np.testing.assert_array_equal(entry[f'stiffness_{index}'], step.stiffness)
        sample = windows._sample(replay, mesh, valid, step, position, velocity)
        samples.append(sample.copy())
        _, strain, _, rows = forces(mesh, position, valid)
        nodal += duration * sample['node_force']
        sample.update(active_id=np.where(step.active, model.link_id, -1).astype(np.int32),
                      strain=strain, internal_force=rows.sum(axis=1),
                      total_force=rows.sum(axis=1) + sample['node_force'],
                      node_impulse=nodal.copy(), node_reaction_impulse=np.where(state.fixed[..., None], -nodal, 0))
        impulses = windows._settle(steps[:index + 1], samples)
        sample.update(body_impulse=impulses['linear_impulse'], angular_impulse=impulses['angular_impulse'])
        for field in ('body_force', 'body_torque', 'body_impulse', 'angular_impulse'):
            sample[field] = np.pad(sample[field], ((0, 0), (1, 0), (0, 0)))
        for kind, fields in TRACE.items():
            for field in fields:
                key = field if index == len(steps) - 1 else f'{kind}_{index}_{field}'
                expected[key] = sample[field]
        position, velocity = sample['position'], sample['velocity']
    torque = expected['angular_impulse'][:, 1, 2:3] / DT
    drive = torque + entry['ctrl']
    speed = entry['qvel'] + drive * DT
    expected.update(qfrc_coupling=torque, qfrc_actuator=drive, qacc=drive, qvel=speed, qpos=angle + DT * speed,
                    time=entry['time'] + DT)
    rules = {}
    for key, value in expected.items():
        exact = key == 'time' or value.dtype.kind == 'i'
        expected[key] = value.astype(np.int32 if value.dtype.kind == 'i' else np.float32)
        rules[key] = dict(kind='exact' if exact else 'float')
    return expected, rules


@pytest.fixture(scope='module', autouse=True)
def cleanup():
    before = set(registry._PROVIDED)
    yield
    for key in set(registry._PROVIDED) - before:
        if key[0] == 'kernel' and key[1].startswith(CAPABILITY + '_'):
            registry._PROVIDED.pop(key)
    launcher.set_recorder(None)


@pytest.fixture(scope='module')
def measured():
    case = next(_cases(17, [(256, tuple(np.diff(SOFT[0]).tolist()))]))
    previous = {}
    sim, _ = extension_case_runner.warm_up(case, snapshot=previous)
    sim.step(1)
    sim.reset()
    sim.write(**case['inputs'])
    results = []
    independent = previous.copy()
    worst = 0.
    for frame in case['frames']:
        sim.write(**frame)
        entry = sim.read(*previous)
        for name, value in (previous | frame).items():
            assert entry[name].tobytes() == value.tobytes(), name
        expected, rules = case['reference'](entry)
        sample = extension_case_runner.measure(sim, case['nenv'], case['segments'])
        actual = sim.read(*case['outputs'])
        previous = sim.read(*previous)
        free, _ = case['reference'](independent | frame)
        independent.update(free)
        worst = max(worst, *(windows._ratio(actual[name], value, name) for name, value in free.items()
                             if value.dtype.kind == 'f'))
        results.append((entry, actual, expected, rules, sample))
    return results


@pytest.mark.parametrize('frame', range(3))
def test_chip_window(measured, frame):
    entry, actual, expected, rules, sample = measured[frame]
    extension_case_runner.compare(actual, expected, rules, len(entry['time']))
    count = sum(name.startswith('dt_') for name in entry)
    segments = sample['plan']['steps']
    extension, = [step for step in segments if step['segment'] == f'{CAPABILITY}_{count}']
    sequence = ('fem_com_motion', *LEAVES * count, 'coupling_generalized_load', 'fem_rigid_add')
    assert [event['kernel'] for event in extension['launches']] == [name for name in sequence for _ in range(2)]
    fixed = entry['fixed'].astype(bool)
    for index in range(count):
        prefix = '' if index == count - 1 else f'commit_{index}_'
        for field in fem.MOTION:
            assert actual[prefix + field][fixed].tobytes() == entry[field][fixed].tobytes()
        exchange = '' if index == count - 1 else f'exchange_{index}_'
        inactive = entry[f'active_{index}'] == 0
        np.testing.assert_array_equal(actual[exchange + 'point_force'][inactive], 0)
    if frame == 2:
        for field in ('node_impulse', 'body_impulse', 'angular_impulse', 'qfrc_coupling', 'qacc'):
            np.testing.assert_array_equal(actual[field], 0)
    else:
        assert np.any(actual['angular_impulse']) and np.any(actual['body_impulse'])


@pytest.mark.parametrize('frame', range(3))
def test_two_sides(measured, frame):
    entry, actual, *_ = measured[frame]
    count = sum(name.startswith('dt_') for name in entry)
    linear, angular = np.zeros((2, len(entry['time']), 3))
    center = np.array([.125, -.25, .125])
    position = entry['position']
    previous = np.zeros_like(position)
    for index in range(count):
        exchange = '' if index == count - 1 else f'exchange_{index}_'
        commit = '' if index == count - 1 else f'commit_{index}_'
        duration = entry[f'dt_{index}'][:, :1, None]
        impulse = actual[exchange + 'point_force'].astype(float) * duration
        arm = actual[exchange + 'anchor_position'] - center
        point = actual[exchange + 'point_position'] - center
        current = actual[commit + 'node_impulse']
        material_moment = np.cross(position - center, current - previous).sum(axis=1)
        _check(material_moment.astype(np.float32), np.cross(point, impulse).sum(axis=1))
        previous, position = current, actual[commit + 'position']
        linear += impulse.sum(axis=1)
        angular += np.cross(arm, impulse).sum(axis=1)
        _check(actual[commit + 'node_impulse'].sum(axis=1), linear)
        _check(actual[commit + 'body_impulse'][:, 1], -linear)
        _check(actual[commit + 'angular_impulse'][:, 1], -angular)


@pytest.mark.parametrize('field,source', [('body_impulse', 'body_force'), ('angular_impulse', 'body_torque')])
@pytest.mark.parametrize('fault', ['repeat_last', 'omit_first', 'carry'])
def test_wrong_window(measured, field, source, fault):
    entry, actual, expected, rules, _ = measured[2 if fault == 'carry' else 0]
    if fault == 'carry':
        delta = measured[1][1][field]
    elif fault == 'repeat_last':
        last = sum(name.startswith('dt_') for name in entry) - 1
        delta = actual[source] * entry[f'dt_{last}'][:, :1, None]
    else:
        delta = -actual['commit_0_' + field]
    with pytest.raises(ValueError, match=field):
        extension_case_runner.compare(actual | {field: actual[field] + delta}, expected, rules, len(delta))


@pytest.mark.parametrize('field', ['qpos', 'qvel'])
def test_double_rigid_update(measured, field):
    entry, actual, expected, rules, _ = measured[0]
    delta = DT * (actual['qvel'] if field == 'qpos' else actual['qacc'])
    with pytest.raises(ValueError, match=field):
        extension_case_runner.compare(actual | {field: actual[field] + delta}, expected, rules, len(entry['time']))
