"""Replay each public step from its actual entry, including both interface works."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.fem_rigid import fem_rigid_step
from neuron_sim.runtime import launcher
from neuron_sim.fem.core import step_fem
from neuron_sim.runtime.step_extension import read_state
from neuron_sim.sim import Sim
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from tests.support.chip_probe import resources
from tests.solver.core.test_warmstart_writeback_behaviour import _compiled_launch
from tests.support.cases.fem_interface_work import _transfer
from tests.constraint.core.test_efc_jac import compile_program
from tests.fem.core.test_fem_step_state import _case

XML = '''<mujoco><option timestep="0.015625" gravity="0 0 0"/>
<worldbody><body><joint name="pivot" type="hinge" axis="0 0 1"/>
<inertial pos=".125 0 0" mass="2" diaginertia=".5 .5 1"/></body></worldbody>
<actuator><motor joint="pivot"/></actuator></mujoco>'''
DT = np.float32(1 / 64)


def _scene(count, device, history, edges, *, connected=True):
    mesh, nodes = _case(count)
    points = np.array([[.25, .25, .125], [.5, 0, 0], [.25, -.25, -.125]], np.float32)
    anchors = np.array([[.5, .125, 0], [-.25, .25, .125], [.25, -.5, 0]], np.float32)
    links = fem_rigid_exchange.bind(mesh.reference, mesh.tets, points, np.array([[0], [1], [1]]),
                                    np.array([1, 1, 0]), anchors, 2, node_id=mesh.node_id,
                                    element_id=mesh.element_id, link_id=np.array([29, 72, 11]))
    controls = exchange.make_data(links, count)
    controls.active[:] = connected
    controls.active[1::3, 1] = False
    controls.stiffness[:] = [2, 1, 3]
    controls.damping[:] = [.125, .25, .5]
    sim = Sim(XML, count, device)
    sim.write(qvel=np.full((count, 1), .5, np.float32), ctrl=np.full((count, 1), .125, np.float32),
              qfrc_applied=np.full((count, 1), -.0625, np.float32))
    fem_rigid_step.enable(sim, mesh, nodes, links, controls, history=history, edges=edges)
    return sim, mesh, links, controls


@pytest.fixture(params=['reference', 'nki', 'trn2'])
def backend(request, monkeypatch, tmp_path):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    mode = request.param
    seen = []
    original = _conv.Kernel.simulate_batch
    if mode == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    folders = {}

    def launch(kernel, *args):
        if not kernel.segment.startswith(('fem_', 'coupling_')):
            return original(kernel, *args)
        seen.append(kernel.segment)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if mode == 'nki':
            with simulator_only():
                return original(kernel, *args)
        if kernel.build_key in folders:
            return _compiled_launch(kernel, args, folders[kernel.build_key])
        folder = tmp_path / str(len(folders))
        folders[kernel.build_key] = folder
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            result, seconds, counts = compile_program(kernel, args, folder)
        report = resources(folder)
        assert counts and 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return result

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    yield 'reference' if mode == 'reference' else 'sim', seen
    launcher.set_recorder(None)


def _check(actual, expected, name):
    if expected.dtype.kind != 'f':
        assert_array_equal(actual, expected)
        return
    reference = expected.astype(np.float64)
    ratio = np.max(abs(actual - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference))))
    assert ratio <= 1, (name, ratio)
    return ratio


def _frame(sim, mesh, links, controls, edges, history):
    before = read_state(sim)
    nodes = state.FemData(sim._data.nenv, np.float32, **{spec.name: before[spec.name] for spec in state.FIELDS})
    rigid = sim.read('qpos', 'qvel', 'time')
    angle = rigid['qpos'][:, 0]
    controls.xquat[:, 1, 0] = np.cos(angle / 2)
    controls.xquat[:, 1, 3] = np.sin(angle / 2)
    controls.xpos[:, 1, 0] = np.cos(angle) / 8
    controls.xpos[:, 1, 1] = np.sin(angle) / 8
    controls.omega[:, 1, 2] = rigid['qvel'][:, 0]
    controls.body_velocity[:] = np.cross(controls.omega, controls.xpos)
    controls.body_fixed[:, 0] = True
    sim.step()
    after = read_state(sim)
    end = sim.read('qpos', 'qvel', 'qfrc_actuator', 'time', 'qfrc_applied')
    assert_array_equal(after['fem_frame'], before['fem_frame'] + 1)
    assert_array_equal(end['time'], rigid['time'] + DT)
    assert_array_equal(end['qfrc_applied'], -.0625)
    impulse = np.zeros_like(controls.xpos)
    moment = np.zeros_like(impulse)
    worst = 0
    for index, duration in enumerate(np.diff(edges)):
        dt = np.float32(duration / edges[-1]) * DT
        entry = fem_rigid_exchange.run(links, controls.replace(position=nodes.position, velocity=nodes.velocity,
                                                               fixed=nodes.fixed))
        actual = entry.replace(**{name: after['link_' + name][:, index] for name in exchange.BINDING.writes})
        for name in exchange.BINDING.writes:
            worst = max(worst, _check(getattr(actual, name), getattr(entry, name), name) or 0)
        response = step_fem._run(mesh, nodes.replace(dt=np.full_like(nodes.dt, dt)), history=history)
        force = response.element_force if history else response.elastic_force + response.viscous_force
        load = entry.node_force if history else response.nodal_load + entry.node_force
        moved = fem_nodal_step(mesh.tets, force, nodes.valid, load, response.inv_mass, nodes.fixed,
                               nodes.position, nodes.velocity, dt)
        nodes = response.replace(position=moved.position, velocity=moved.velocity, total_force=moved.total_force)
        if not history:
            nodes = nodes.replace(reaction=np.where(nodes.fixed[..., None], -moved.total_force, 0))
        impulse += entry.body_force * dt
        moment += entry.body_torque * dt
        _check(after['substep_position'][:, index], nodes.position, 'substep')
        target = end['qpos'][:, 0] if index == len(edges) - 2 else angle
        quat, com = controls.xquat.copy(), controls.xpos.copy()
        quat[:, 1, 0], quat[:, 1, 3] = np.cos(target / 2), np.sin(target / 2)
        com[:, 1, 0], com[:, 1, 1] = np.cos(target) / 8, np.sin(target) / 8
        endpoint = entry.replace(position=nodes.position, xpos=com, xquat=quat)
        expected = _transfer(links, entry, endpoint, dt)
        got = _transfer(links, actual, endpoint.replace(position=after['substep_position'][:, index]), dt)
        for name in expected._fields:
            _check(getattr(got, name), getattr(expected, name), name)
    for name in fem_rigid_step._outputs(history):
        worst = max(worst, _check(after[name], getattr(nodes, name), name))
    _check(after['body_impulse'], impulse, 'impulse')
    _check(after['angular_impulse'], moment, 'moment')
    _check(after['support_impulse'][:, 0], -impulse[:, 0], 'support')
    torque = (moment + np.cross(controls.xpos, impulse))[:, 1, 2:3] / DT
    _check(after['qfrc_coupling'], torque, 'projection')
    _check(end['qfrc_actuator'], np.full_like(torque, .125), 'drive')       # the drive alone; the link is in qfrc_coupling
    velocity = rigid['qvel'] + DT * (torque + .0625) / (1 + 2 / 64)
    _check(end['qvel'], velocity, 'velocity')
    _check(end['qpos'], rigid['qpos'] + DT * velocity, 'angle')


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count,history,edges,frames', [
    (1, False, (0, 1), 1), (7, True, (0, 1), 1), (129, True, (0, 1, 4), 2),
    (3, False, (0, 1, 3), 1), (1, True, (0, 1, 3, 8), 1), (7, True, (0, 1), 2),
])
def test_public_step(backend, count, history, edges, frames):
    device, seen = backend
    scene = _scene(count, device, history, edges)
    for _ in range(frames):
        _frame(*scene, edges, history)
    batches = frames * ((count + 127) // 128) if device == 'sim' else 0
    for name in ('coupling_point_motion', 'coupling_wrench_merge', 'coupling_generalized_load'):
        assert seen.count(name) == batches
    for name in ('fem_rigid_exchange', 'fem_history_step' if history else 'fem_step_entry', 'fem_nodal_step'):
        assert seen.count(name) == batches * (len(edges) - 1)


@pytest.mark.simulator
@pytest.mark.parametrize('fault,field', [('omit', 'impulse'), ('double', 'velocity'), ('center', 'moment')])
def test_nki_detect_fault(monkeypatch, fault, field):
    """A corrupted merge input shows in the impulse or the moment; a settlement that applies the link load twice
    (the coupled acceleration reads ``qfrc_coupling`` doubled) shows in the body velocity, while the drive
    (``qfrc_actuator``) and the projection (``qfrc_coupling``) stay right."""
    from neuron_sim.runtime import conv as _conv

    original = _conv.Kernel.simulate_batch

    def corrupt(kernel, *args):
        if kernel.segment == 'coupling_wrench_merge' and fault != 'double':
            args = list(args)
            name = 'active' if fault == 'omit' else 'point'
            index = kernel.input_names.index(name)
            args[index] = args[index].copy()
            if fault == 'omit':
                args[index][:, :, :3] = 0
            else:
                args[index][:, :, :2] = args[0][:, :, 1:2]
        if kernel.segment == 'coupled_acceleration' and fault == 'double':
            args = list(args)
            index = kernel.input_names.index('qfrc_coupling')
            args[index] = 2 * args[index]
        return original(kernel, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', corrupt)
    edges = (0, 1, 4)
    scene = _scene(7, 'sim', True, edges)
    with pytest.raises(AssertionError, match=field):
        _frame(*scene, edges, True)


@pytest.mark.simulator
@pytest.mark.parametrize('device', ['reference', pytest.param('sim', id='nki')])
def test_forward_does_not_settle(device):
    edges = (0, 1, 3)
    scene = _scene(3, device, True, edges)
    sim = scene[0]
    initial = read_state(sim)
    sim.forward()
    sim.step(0)
    for name, value in read_state(sim).items():
        assert_array_equal(value, initial[name])
    _frame(*scene, edges, True)


@pytest.mark.parametrize('history', [False, True])
def test_reference_disconnected_matches_isolated_fem(history):
    sim, mesh, _, _ = _scene(3, 'reference', history, (0, 1), connected=False)
    before = read_state(sim)
    data = state.FemData(3, np.float32, **{spec.name: before[spec.name] for spec in state.FIELDS})
    isolated = Sim(XML, 3)
    step_fem.enable(isolated, mesh, data, history=history)
    sim.step(2)
    isolated.step(2)
    actual = read_state(sim)
    assert_array_equal(actual['qfrc_coupling'], 0)
    for name in (*state.STATE, 'internal_force'):
        assert_array_equal(actual[name], read_state(isolated)[name])


@pytest.mark.simulator
def test_nki_actual_load_intervals(monkeypatch):
    from neuron_sim.runtime import conv as _conv

    edges = (0, 1, 3, 8)
    sim, _, links, controls = _scene(7, 'sim', True, edges)
    initial = read_state(sim)
    original = _conv.Kernel.simulate_batch
    intervals = []

    def observe(kernel, *args):
        if kernel.segment == 'coupling_wrench_merge':
            inputs = dict(zip(kernel.input_names, args, strict=True))
            intervals.append({name: inputs[name][:7].reshape(7, 3, 3, -1).copy()
                              for name in ('start', 'end', 'point', 'reaction')})
        return original(kernel, *args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', observe)
    sim.step()
    block, = intervals
    ticks = np.array(edges, np.float32) * DT / 8
    for name, expected in (('start', ticks[:-1]), ('end', ticks[1:])):
        assert_array_equal(block[name], np.broadcast_to(expected[None, :, None, None], block[name].shape))
    final = read_state(sim)
    assert_array_equal(block['point'], final['link_anchor_position'])
    assert_array_equal(block['reaction'], final['link_point_force'])
    weights = np.array([[0, .25, 0, .375, .125, .25], [0, .5, 0, .5, 0, 0],
                        [.25, .25, .125, .375, 0, 0]], np.float32)
    anchor = links.local_anchor.copy()
    anchor[:2, 0] += .125
    speed = np.cross(np.array([0, 0, .5], np.float32), anchor)
    speed[2] = 0
    force = controls.stiffness[..., None] * (anchor - weights @ initial['position'])
    force += controls.damping[..., None] * (speed - weights @ initial['velocity'])
    force[~controls.active] = 0
    _check(block['reaction'][:, 0], force, 'closed-form force')
    _check(final['link_node_force'][:, 0], weights.T @ force, 'shared node scatter')
    assert_array_equal(final['position'][initial['fixed']], initial['position'][initial['fixed']])
    assert_array_equal(final['velocity'][initial['fixed']], initial['velocity'][initial['fixed']])
    angle = sim.read('qpos')['qpos'][:, 0]
    endpoint = controls.replace(position=final['position'])
    endpoint.xpos[:, 1, 0], endpoint.xpos[:, 1, 1] = np.cos(angle) / 8, np.sin(angle) / 8
    endpoint.xquat[:, 1, 0], endpoint.xquat[:, 1, 3] = np.cos(angle / 2), np.sin(angle / 2)
    chord = np.zeros((7, 3, 3), np.float32)
    cosine, sine = np.cos(angle[:, None]) - 1, np.sin(angle[:, None])
    chord[:, :2, 0] = cosine * anchor[:2, 0] - sine * anchor[:2, 1]
    chord[:, :2, 1] = sine * anchor[:2, 0] + cosine * anchor[:2, 1]
    previous = initial['position']
    rigid_work = np.zeros((7, 3), np.float32)
    for index, duration in enumerate(np.diff(ticks)):
        position = final['substep_position'][:, index]
        entry = controls.replace(position=previous, node_force=final['link_node_force'][:, index],
                                 point_force=block['reaction'][:, index], anchor_position=block['point'][:, index])
        transfer = _transfer(links, entry, endpoint.replace(position=position), duration)
        material_work = (entry.point_force * (weights @ (position - previous))).sum(axis=(1, 2))
        _check(transfer.node_work.sum(axis=1), material_work, 'node work')
        rigid_work += transfer.anchor_work * (duration / DT)
        previous = position
    average = np.einsum('eslc,s->elc', block['reaction'], np.diff(ticks) / DT)
    _check(rigid_work, -(average * chord).sum(axis=2), 'duration-weighted anchor work')
