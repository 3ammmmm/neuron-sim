"""Replay the two physical leaves against independent cable and exchange calculations.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core import cable_step_state as schema
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from neuron_sim.coupling.cable_rigid import cable_rigid_ports
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange
from neuron_sim.runtime import loader
from tests.cable.supports import test_cable_endpoint_work as scenarios
from tests.support.cases.cable_endpoint_work import rigid_work

KEY = 2**26 + 19
MATERIAL = {KEY: batch.Binding(.125, .25, 1.5)}
DT = .5
GRID = schema.Dimensions(1, 3)
ENDS = [0, 2]


@pytest.fixture(scope='module')
def model():
    xml = '''<mujoco><custom><numeric name="cable_ncable" data="1"/>
             <numeric name="cable_capacity" data="3"/></custom><worldbody><body/></worldbody></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def launch(kernel, args):
        if request.param == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        from nki import _config

        from tests.support import compiled
        from tests.support.chip_probe import resources

        folder = tmp_path_factory.mktemp(kernel.segment)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(path).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    return launch


def run(model, plan, inputs, execute, *, settle_only=False):
    from neuron_sim.runtime import resident_plan as _resident_plan

    count = len(inputs['frame'])
    specs = plan.inputs | plan.values
    values = dict(inputs)
    for stage in plan.steps[int(settle_only):]:
        leaf = _resident_plan._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs)
        data = SimpleNamespace(nenv=count, **{port: values[name] for port, name in leaf.inputs.items()})
        chunks = [execute(leaf.kernel, args) for args in leaf.kernel.batches(data)]
        for port, parts in zip(leaf.kernel.writes, zip(*chunks, strict=True), strict=True):
            name = leaf.outputs[port]
            spec = specs[name]
            output = np.concatenate(parts).reshape(-1, *spec.shape)
            assert output.dtype == spec.dtype and len(output) == 128 * len(chunks)
            equal(output[count:], np.broadcast_to(output[0], output[count:].shape))
            values[name] = output[:count]
    return {port: values[name] for port, name in plan.outputs.items()}


def check(name, actual, expected):
    assert actual.shape == expected.shape, name
    if expected.dtype.kind != 'f':
        equal(actual, expected, err_msg=name)
        return
    reference = expected.astype(float)
    error = abs(actual - reference)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
    assert ratio.max() <= 1, (name, ratio.max(), ratio.argmax())


def target_grid(old, frame):
    state = batch.State(**schema.unpack(GRID, old))
    state.velocity[:, 0, ENDS, 0] = [-.03125, .0625]
    state.position[:, 0, ENDS, 0] += DT * state.velocity[:, 0, ENDS, 0]
    state.arc[:] = [3.25, 3.5, 4.75] if frame == 1 else [3, 4, 5]
    state.node_id[..., 1] = 17 if frame == 1 else 11
    state.arc[state.reverse] = state.arc[state.reverse, ::-1]
    return schema.pack(GRID, state, length=old['length'], moving=np.ones_like(old['moving']))


def reference(old, target, speed):
    source = batch.State(**schema.unpack(GRID, old))
    initial = batch.State(**schema.unpack(GRID, target))
    restored = batch.restore(source._replace(fixed=np.zeros_like(source.fixed)), initial)
    response = batch.run(MATERIAL, restored, DT)
    step = cable_winch.run(restored.position[:, 0], restored.velocity[:, 0], [0, 1, 0], [[0, 1], [1, 2]],
                           target['length'][:, 0], speed, .5, 2., response.node_force[:, 0], DT, 1)
    step.velocity[:, ENDS] = initial.velocity[:, 0, ENDS]
    current = response.state._replace(position=step.position[:, None], velocity=step.velocity[:, None])
    return schema.pack(GRID, current, length=step.length[:, None], moving=target['moving'],
                       reaction=step.reaction[:, None], tension=step.tension[:, None],
                       actual_change=step.actual_change[:, None], work=step.work[:, None])


def frame_inputs(old, target, previous, frame, speed):
    from neuron_sim.cable.core import cable_step_entry
    from neuron_sim.coupling.cable_rigid import cable_rigid_resident

    count = len(old['arc'])
    packed = cable_step_entry.bind(GRID, target, MATERIAL, DT, previous=old, speed=speed, min_length=.5, max_length=2.)
    inputs = {name: getattr(packed, name) for name in cable_step_entry.BINDING.reads}
    if previous is not None:
        inputs.update(old_ids=previous['old_ids'], old=previous['old'])
        if frame == 3:
            inputs['controls'] = previous['controls']
    ledger = (dict(committed=np.full(count, -1), history_id=np.full((count, 2), -1),
                   history_impulse=np.zeros((count, 2, 3), np.float32)) if previous is None else
              {name: previous[name] for name in cable_rigid_ports.HISTORY})
    args = scenarios.connections(target, 'mixed', frame, ledger)
    if count > 1:
        link = frame % 2
        args['target_node'][:, link] = -1
        args['coordinate'][:, link] = 3.75
        args['body_id'][1::3, link] = 0
        if frame == 2:
            args['connection_id'][::2, link] = -1
        if frame == 0:
            args['rest_length'][:, 1] = 2.
    inputs.update({name: args[name] for name in cable_rigid_resident.BINDING.reads if name not in inputs})
    return inputs, args


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(model, execute, request):
    from neuron_sim.cable.core import cable_step_entry
    from neuron_sim.coupling.cable_rigid import cable_rigid_resident
    from neuron_sim.runtime import resident_plan as _resident_plan

    count = request.param
    plan = cable_rigid_resident.build(model, 2, iterations=1)
    assert isinstance(plan, _resident_plan.Plan)
    assert not set(cable_rigid_ports.IMPULSES).intersection(plan.outputs)
    old = scenarios.initial(count, np.float32)
    old['cable_id'][:] = KEY
    old['reverse'][2::4] = True
    old['arc'][2::4] = [5, 4, 3]
    old['endpoint_id'][2::4] = [29, 73]
    old['length'][:] = 1.25
    old['mass'][:] = [1, 2]
    old['temperature'][:] = [20, 24]
    old['internal_extension'][:] = [.03125, .0625]
    previous = None
    frames = []
    for frame, speed in enumerate((.125, -1., .25, .25)[:4 if count == 129 else 1]):
        target = target_grid(old, frame)
        inputs, args = frame_inputs(old, target, previous, frame, speed)
        actual = run(model, plan, inputs, execute)
        expected = reference(old, target, speed)
        args.update({name: expected[name] for name in cable_rigid_ports.CURRENT})
        loads = cable_rigid_exchange.run(**args)
        frames.append((inputs, actual, expected, loads))
        if count == 1:
            work = rigid_work(old, expected, args)
            for name in ('anchor_position', 'anchor_velocity', 'body_force', 'body_torque'):
                check(name, actual[name], work[name])
        old = cable_step_entry.unpack(GRID, target, SimpleNamespace(restored=actual['old'],
                                                                   diagnostics=actual['diagnostics']))
        previous = actual
    return frames


@pytest.mark.simulator
def test_material_state(trajectory):
    for inputs, actual, expected, _ in trajectory:
        equal(actual['old_ids'], inputs['new_ids'])
        for name in ('arc', 'node_id', 'cable_id', 'reverse', 'position', 'velocity', 'length', 'reaction'):
            check(name, actual[name], expected[name])
        check('segment_tension', actual['segment_tension'], expected['tension'])
        check('carry', actual['controls'][..., :-1, 10], expected['length'])
        for name in ('position', 'velocity'):
            equal(actual[name][expected['fixed']].view('u4'), expected[name][expected['fixed']].view('u4'))
        for column, name in ((7, 'reference_length'), (8, 'mass'), (12, 'plastic_stretch'),
                             (13, 'internal_extension'), (14, 'temperature')):
            check(name, actual['old'][..., :-1, column], expected[name])
        check('momentum', actual['old'][..., :-1, 9:12], expected['momentum'])
        for column, name in ((12, 'actual_change'), (13, 'work')):
            check(name, actual['diagnostics'][..., :-1, column], expected[name])


@pytest.mark.simulator
@pytest.mark.parametrize('names', [('active', 'left', 'right', 'cable_slot', 'fraction', 'material'),
                                   ('point', 'point_velocity', 'anchor_position', 'anchor_velocity'),
                                   ('tension', 'point_force', 'node_force'), ('body_force', 'body_torque'),
                                   cable_rigid_ports.HISTORY])
def test_exchange(trajectory, names):
    for _, actual, _, expected in trajectory:
        for name in names:
            check(name, actual[name], getattr(expected, name))


@pytest.mark.simulator
def test_transitions(trajectory):
    first = trajectory[0][1]
    equal(first['segment_tension'], 0)
    assert np.any(first['body_torque'] != 0)
    if len(trajectory) == 4:
        second, released, restored = (frame[1] for frame in trajectory[1:])
        for row in (0, 128):
            assert first['left'][row, 0] == 0 and second['left'][row, 1] == 1
            assert first['tension'][row, 1] == 0 < second['tension'][row, 0]
            assert np.any(second['segment_tension'][row] > 0)
            assert not released['active'][row, 0] and released['history_id'][row, 0] == -1
            equal(released['history_impulse'][row, 0], 0)
            equal(released['point_force'][row, 0], 0)
            assert restored['active'][row, 1] and restored['left'][row, 1] == 0
            equal(restored['history_impulse'][row, 1], DT * restored['point_force'][row, 1])
        assert released['active'][1, 0]
        assert not np.array_equal(second['position'][0], second['position'][128])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['stale_grid', 'missing_torque', 'double_load', 'replay'])
def test_settlement_guards(model, execute, monkeypatch, fault):
    from neuron_sim.cable.core import cable_step_entry
    from neuron_sim.coupling.cable_rigid import cable_rigid_resident

    old = scenarios.initial(7, np.float32)
    old['cable_id'][:] = KEY
    target = target_grid(old, 1)
    inputs, args = frame_inputs(old, target, None, 1, -.25)
    current = reference(old, target, -.25)
    args.update({name: current[name] for name in cable_rigid_ports.CURRENT})
    expected = cable_rigid_exchange.run(**args)
    packed = cable_step_entry.bind(GRID, current, MATERIAL, DT)
    inputs.update(next_old=packed.initial, next_diagnostics=np.zeros_like(packed.initial))
    original = cable_rigid_resident.exchange.emit

    def corrupt(cx, *sizes):
        original(cx, *sizes)
        if fault == 'missing_torque':
            torque = cx.fields['body_torque']
            cx.issue('fill', torque, torque, 0.)
        if fault == 'double_load':
            force = cx.fields['node_force']
            cx.issue('add', force, force, force)

    monkeypatch.setattr(cable_rigid_resident.exchange, 'emit', corrupt)
    plan = cable_rigid_resident.build(model, 2, iterations=1)
    if fault == 'stale_grid':
        inputs['next_old'] = inputs['old']
    if fault == 'replay':
        inputs.update({name: getattr(expected, name) for name in cable_rigid_ports.HISTORY})
    actual = run(model, plan, inputs, execute, settle_only=True)
    if fault == 'replay':
        for name in cable_rigid_ports.FORCES:
            equal(actual[name], 0)
        for name in cable_rigid_ports.HISTORY:
            equal(actual[name], inputs[name])
    else:
        name = {'stale_grid': 'left', 'missing_torque': 'body_torque', 'double_load': 'node_force'}[fault]
        with pytest.raises(AssertionError, match=name):
            check(name, actual[name], getattr(expected, name))
