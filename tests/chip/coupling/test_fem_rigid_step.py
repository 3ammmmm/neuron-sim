"""Continuous public Trainium steps against samples and a closed-form hinge."""

from functools import partial
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.runtime import launcher
from neuron_sim.runtime.extension import step_physics_hooks
from neuron_sim.sim import Sim
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from tests.support.cases import fem_rigid_sequence as sequence
from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import XML
from tests.fem.core.test_fem_step_state import _case
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

SOURCE = XML.replace('0.015625', str(sequence.WINDOW))
DT = np.float32(sequence.WINDOW)
SCENES = (('single', 1, (8,)), ('shared', 7, (4, 4)), ('uneven', 128, (1, 2, 5)),
          ('moving', 128, (2, 6)), ('tail', 127, (1, 2, 5)), ('reload', 256, (3, 5)))
SEGMENTS = ('fem_rigid_elastic', 'fem_rigid_snapshot', 'fem_rigid_exchange', 'fem_step_entry',
            'fem_rigid_commit', 'fem_rigid_trace', 'fem_rigid_hold_state', 'fem_rigid_hold_nodes',
            'fem_rigid_hold_links', 'fem_rigid_settle')
OUTPUTS = (*fem.BINDING.writes, *('link_' + name for name in exchange.BINDING.writes), 'substep_position',
           'body_impulse', 'angular_impulse', 'support_impulse', 'support_angular_impulse', 'qfrc_coupling',
           'qfrc_actuator', 'qvel', 'qpos', 'time', 'fem_frame')


def _scene(rng, count, widths):
    source = sequence._inputs(rng, count, widths)
    mesh, nodes = _case(count)
    mesh.reference = sequence.REST.copy()
    mesh.tets = sequence.TETS.astype(np.int32)
    for name, values in zip(fem.ELASTIC, sequence.MATERIAL[:4], strict=True):
        getattr(mesh, name)[mesh.material_index] = values
    nodes.position[:] = source['position']
    nodes.velocity[:] = source['velocity']
    nodes.fixed[:] = source['fixed']
    nodes.valid[:] = True
    nodes.density[:] = sequence.MATERIAL[4]
    nodes.acceleration.fill(0)
    links = fem_rigid_exchange.bind(mesh.reference, mesh.tets, sequence.POINTS, np.array([[0], [1]]),
                                    np.ones(2, int), sequence.LOCAL, 2, node_id=mesh.node_id,
                                    element_id=mesh.element_id, link_id=np.array([81, 181]))
    controls = exchange.make_data(links, count)
    controls.stiffness[:] = source['stiffness']
    controls.damping[:] = source['damping']
    controls.active[:] = True
    return mesh, nodes, links, controls


def _reference(links, widths, entry):
    count = len(entry['time'])
    angle = entry['qpos'][:, 0]
    state = exchange.make_data(links, count).replace(**{name: entry[name] for name in
        ('position', 'velocity', 'fixed', 'body_fixed', 'active', 'stiffness', 'damping')})
    state.xquat[:, 1, 0] = np.cos(angle / 2)
    state.xquat[:, 1, 3] = np.sin(angle / 2)
    state.xpos[:, 1, 0] = np.cos(angle) / 8
    state.xpos[:, 1, 1] = np.sin(angle) / 8
    state.omega[:, 1, 2] = entry['qvel'][:, 0]
    state.body_velocity[:] = np.cross(state.omega, state.xpos)
    records = []
    start = entry['time'].reshape(count)
    for width in widths:
        duration = DT * np.float32(width / sum(widths))
        sample = fem_rigid_exchange.run(links, state)
        base = fem_elastic_step(sequence.REST, sequence.TETS, state.position, state.velocity,
                                *sequence.MATERIAL, entry['acceleration'], entry['valid'], state.fixed, duration)
        moved = fem_nodal_step(sequence.TETS, base.elastic_force + base.viscous.element_force, entry['valid'],
                               base.mass_load.nodal_load + sample.node_force, base.mass_load.inv_mass,
                               state.fixed, state.position, state.velocity, duration)
        fields = {name: getattr(sample, name) for name in exchange.BINDING.writes}
        records.append(dict(start=start, end=start + duration, anchor_force=-sample.point_force,
                            position=moved.position, **fields))
        start = start + duration
        state = state.replace(position=moved.position, velocity=moved.velocity)
    trace = sequence._stack(records)
    linear, moment = sequence.settle(trace, state.xpos[:, 1:], int(entry['fem_frame'][0]))
    load = (moment + np.cross(state.xpos[:, 1:], linear))[:, 0, 2:3] / DT
    # The link's load goes to qfrc_coupling and the coupled acceleration adds it; qfrc_actuator is the drive alone.
    velocity = entry['qvel'] + DT * (entry['ctrl'] + load + entry['qfrc_applied']) / (1 + 2 / 64)
    result = {'link_' + name: trace[name] for name in exchange.BINDING.writes}
    result['link_active_id'] = result['link_active_id'].astype(np.int32)
    result.update({name: getattr(base.mass_load, name) for name in ('element_mass', 'element_load', 'inv_mass',
                                                                   'nodal_mass', 'nodal_load')})
    result.update(**moved._asdict(), reaction=np.where(state.fixed[..., None], -moved.total_force, 0),
                  strain=base.strain, second_piola=base.second_piola, first_piola=base.first_piola,
                  elastic_force=base.elastic_force, viscous_force=base.viscous.element_force,
                  substep_position=trace['position'], body_impulse=np.pad(linear, ((0, 0), (1, 0), (0, 0))),
                  angular_impulse=np.pad(moment, ((0, 0), (1, 0), (0, 0))), support_impulse=np.zeros_like(state.xpos),
                  support_angular_impulse=np.zeros_like(state.xpos), qfrc_coupling=load, qfrc_actuator=entry['ctrl'],
                  qvel=velocity, qpos=entry['qpos'] + DT * velocity, time=entry['time'] + DT,
                  fem_frame=entry['fem_frame'] + 1)
    exact = ('link_active_id', 'time', 'fem_frame')
    return result, {name: dict(kind='exact' if name in exact else 'float') for name in result}


def _drives(rng, count):
    inputs = dict(qpos=rng.uniform(-.2, .2, (count, 1)).astype(np.float32),
                  qvel=rng.uniform(.25, .75, (count, 1)).astype(np.float32),
                  ctrl=np.full((count, 1), .125, np.float32), qfrc_applied=np.full((count, 1), -.0625, np.float32))
    enabled = np.ones((count, 2), bool)
    partial_load = enabled.copy()
    partial_load[np.arange(count), np.arange(count) % 2] = False
    frames = tuple(dict(active=mask) for mask in (enabled, partial_load, ~enabled, enabled))
    return inputs, frames


def cases(capability, seed):
    if capability != 'fem_rigid':
        raise ValueError(capability)
    rng = np.random.default_rng(seed)
    for name, count, widths in SCENES:
        scene = _scene(rng, count, widths)
        edges = tuple(np.cumsum((0, *widths)))
        item, initial = fem_rigid_step.extension(Sim(SOURCE, count, 'sim'), *scene, edges=edges)
        inputs, frames = _drives(rng, count)
        yield dict(name=name, capability=capability, source=SOURCE, nenv=count, inputs=inputs, outputs=OUTPUTS,
                   frames=frames, segments=SEGMENTS, models={}, extensions=(item, step_physics_hooks.coupled_acceleration()),
                   initial=initial,
                   reference=partial(_reference, scene[2], widths))


def _check_launches(sample, widths):
    step, = [step for step in sample['plan']['steps'] if step['segment'] == SEGMENTS[0]]
    assert set(step['resident_commits']) == set(OUTPUTS) - {'qvel', 'qpos', 'time', 'qfrc_actuator'}
    expected = ['fem_rigid_snapshot', *(['fem_rigid_exchange', 'fem_step_entry', 'fem_rigid_commit'] * len(widths)),
                *(['fem_rigid_trace'] * len(widths)), 'fem_rigid_hold_state', 'fem_rigid_hold_nodes',
                'fem_rigid_hold_links', 'fem_rigid_settle']
    assert [kernel for _, kernel in step['resident_leaves']] == expected
    assert sample['accounting']['host_copies'] == 0
    return step


def test_public_mixed_tail():
    count, widths = 129, (1, 2, 5)
    rng = np.random.default_rng(918)
    scene = _scene(rng, count, widths)
    inputs, frames = _drives(rng, count)
    sim = Sim(SOURCE, count, 'trn')
    fem_rigid_step.enable(sim, *scene, edges=tuple(np.cumsum((0, *widths))))
    sim.write(**inputs)
    fields = (*inputs, 'time', 'fem_frame', 'position', 'velocity', *fem.HISTORY, 'fixed', 'valid', 'acceleration',
              'body_fixed', 'active', 'stiffness', 'damping')
    previous = sim.read(*fields)
    sim.step()
    sim.reset()
    sim.write(**inputs)
    for frame in frames:
        sim.write(**frame)
        entry = sim.read(*fields)
        for name, value in (previous | frame).items():
            assert entry[name].tobytes() == value.tobytes()
        reference, rules = _reference(scene[2], widths, entry)
        step = _check_launches(extension_case_runner.measure(sim, count, SEGMENTS), widths)
        actual = sim.read(*OUTPUTS, *fem.HISTORY)
        for name in fem.HISTORY:
            np.testing.assert_array_equal(actual.pop(name), entry[name], err_msg=name)
        extension_case_runner.compare(actual, reference, rules, count)
        loaded = np.any(actual['link_point_force'] != 0, axis=-1)
        np.testing.assert_array_equal(loaded, np.broadcast_to(frame['active'][:, None], loaded.shape))
        if not frame['active'].any():
            for name in ('link_node_force', 'body_impulse', 'angular_impulse', 'qfrc_coupling'):
                np.testing.assert_array_equal(actual[name], 0, err_msg=name)
            np.testing.assert_array_equal(actual['qfrc_actuator'], inputs['ctrl'])
        else:
            assert np.any(actual['link_node_force'][-1, :, 1])
            assert np.any(actual['angular_impulse'][-1, 1])
        previous = {name: actual.get(name, entry[name]) for name in fields}

    last = step['launches'][-1]
    assert last['kernel'] == 'resident_splice' and last['batch'] == 1
    execute = launcher._physical_leaf

    def fail_last(model, leaf, *args):
        execute(model, leaf, *args)
        if leaf.path == last['path']:
            raise RuntimeError('failed final FEM splice')

    with patch.object(launcher, '_physical_leaf', fail_last), pytest.raises(RuntimeError, match='failed final FEM'):
        extension_case_runner.measure(sim, count, SEGMENTS)
    assert launcher.last_run() is None
    after = sim.read(*OUTPUTS)
    for name, value in actual.items():
        np.testing.assert_array_equal(after[name], inputs['ctrl'] if name == 'qfrc_actuator' else value, err_msg=name)
    reference, rules = _reference(scene[2], widths, sim.read(*fields))
    extension_case_runner.measure(sim, count, SEGMENTS)
    extension_case_runner.compare(sim.read(*OUTPUTS), reference, rules, count)


@pytest.mark.parametrize('fault', ['last_sample', 'no_moment', 'repeated_rigid'])
def test_reject_fault(fault):
    case = next(item for item in cases('fem_rigid', 27) if item['name'] == 'uneven')
    count = case['nenv']
    entry = case['initial'] | case['inputs'] | case['frames'][0]
    entry.update(time=np.zeros(count, np.float32), fem_frame=np.zeros(count, np.int32))
    expected, rules = case['reference'](entry)
    actual = expected.copy()
    if fault == 'last_sample':
        actual['body_impulse'] = DT * expected['link_body_force'][:, -1]
        field = 'body_impulse'
    elif fault == 'no_moment':
        actual['qfrc_coupling'] = expected['qfrc_coupling'] - expected['angular_impulse'][:, 1, 2:3] / DT
        field = 'qfrc_coupling'
    else:
        actual['qpos'] = entry['qpos'] + expected['substep_position'].shape[1] * DT * expected['qvel']
        field = 'qpos'
    with pytest.raises(ValueError, match=field):
        extension_case_runner.compare(actual, expected, rules, count)
