"""Replay physical resident slots, including the cable_resident leaf, on both CPU backends.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.sim import Sim
from neuron_sim.cable.core import cable_step_state as schema
from tests.support.chip_probe import resources
from tests.cable.core.test_step_cable_behaviour import XML, cases
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def run(kernel, args):
        if request.param == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        folder = tmp_path_factory.mktemp(kernel.segment)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            outputs, seconds, _ = compile_program(kernel, args, folder)
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    return run


def _checked_program(model):
    from neuron_sim.cable.core import step_cable
    from neuron_sim.cable.core import cable_resident as resident

    program = resident.build(model)
    extension = step_cable.extension(model)
    fields = {field.name: field for field in extension.state}
    advance = program.steps[-1]
    assert fields.keys() == advance.inputs.keys() | advance.outputs.keys()
    for port, name in (advance.inputs | advance.outputs).items():
        field = fields[port]
        assert program.specs[name].shape == field.shape
        assert program.specs[name].dtype == (np.int32 if field.kind == 'int' else np.float32)
    assert advance.inputs['old'] == 'restored'
    assert advance.inputs['controls'] == program.steps[0].outputs['controls']
    outputs = program.steps[0].outputs | advance.outputs
    assert program.commits == {name: outputs[name] for name in resident.BINDING.writes}
    return program


def _advance(program, batches, updates, launch):
    assert not updates.keys() & program.commits.keys() or not batches[0]
    for index, batch in enumerate(batches):
        for name, array in updates.items():
            assert array.shape[1:] == program.specs[name].shape and array.dtype == program.specs[name].dtype
            rows = np.arange(128) + index * 128
            rows[rows >= len(array)] = 0
            batch[name] = array[rows]
    for leaf in program.steps:
        for batch in batches:
            args = tuple(batch[leaf.inputs[port]].reshape(shape)
                         for port, shape in zip(leaf.kernel.reads, leaf.kernel.shapes, strict=True))
            outputs = launch(leaf.kernel, args)
            for port, value in zip(leaf.kernel.writes, outputs, strict=True):
                name = leaf.outputs[port]
                assert value.dtype == program.specs[name].dtype
                batch[name] = value.reshape(128, *program.specs[name].shape)
    for batch in batches:
        batch.update({name: batch.pop(version) for name, version in program.commits.items()})


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(request, launch):
    from neuron_sim.cable.core import cable_resident as resident
    from neuron_sim.cable.core import cable_step_entry as entry

    count = request.param
    model = Sim(XML, count, 'sim')._model
    program = _checked_program(model)
    assert program.steps[-1].kernel.segment == entry.BINDING.segment
    batches = [{} for _ in range((count + 127) // 128)]
    previous = None
    frames = []
    for frame, speed in enumerate((-0.125, -0.625, 1., -0.875)):
        target, controls = cases.inputs(count, min(frame, 2), previous)
        controls['speed'] = speed
        if frame == 1:
            target['length'][1::7] = 1.375
        expected = cases.reference(target, controls, previous)
        if not frame:
            owner = resident.Frames(model, target, cases.MATERIALS, **controls)
            updates = owner.seed
            assert updates.keys() == set(resident.BINDING.reads)
        else:
            target['length'][::7] = 1.375
            target['internal_extension'][::7] = 0
            target['position'][::7, :, 1:-1] = -9
            target['velocity'][::7, :, 1:-1] = 7
            target['tension'][:] = 91
            target['reaction'][:] = -22
            updates = owner.prepare(target, **controls)
        _advance(program, batches, updates, launch)
        state = {}
        for name in program.commits:
            values = np.concatenate([batch[name] for batch in batches])
            equal(values[count:], np.broadcast_to(values[0], values[count:].shape))
            state[name] = values[:count]
        equal(state['old_ids'], updates['new_ids'])
        equal(state['masks'][..., 1], 0)
        previous = owner.read(state['restored'], state['diagnostics'])
        frames.append((previous, expected))
    return frames


@pytest.mark.parametrize('fields', [schema.BATCH, schema.READ_ONLY + ('moving',),
                                    ('actual_length', 'length', 'actual_change', 'work', 'no_response'),
                                    ('predicted_position', 'node_force', 'tension', 'reaction')])
def test_replay(trajectory, fields):
    for actual, expected in trajectory:
        cases.check(actual, expected, fields)


def test_cycle(trajectory):
    first, tight, loose, again = (actual for actual, _ in trajectory)
    equal(first['tension'][0], 0)
    assert np.all(tight['tension'][0] > 0)
    equal(loose['tension'][0], 0)
    assert np.all(again['tension'][0] > 0)
    equal(again['length'][0], loose['length'][0] + again['actual_change'][0])
    assert np.all(again['length'][0] != loose['actual_length'][0])
    assert np.any(loose['internal_extension'][0] != tight['internal_extension'][0])
    assert np.all(tight['reaction'][0, 0, 0] < 0) and np.all(tight['reaction'][0, 0, -1] > 0)
    equal(tight['velocity'][0, 0, -1, 2], 0.125)
    equal(tight['velocity'][0, 0, 0], 0)
    if len(first['arc']) > 1:
        equal(tight['velocity'][3, 0, 0, 0], -0.125)
        equal(tight['length'][1], 1.375 - 0.625 * cases.DT)
    if len(first['arc']) > 128:
        assert not np.array_equal(again['position'][0], again['position'][128])


@pytest.mark.simulator
def test_mismatched_support(launch):
    from neuron_sim.cable.core import cable_resident as resident

    target, controls = cases.inputs(1, 0, None)
    owner = resident.Frames(Sim(XML, 1, 'sim')._model, target, cases.MATERIALS, **controls)
    target['endpoint_id'][:] = target['endpoint_id'][..., ::-1]
    with pytest.raises(ValueError, match='endpoint mismatch'):
        owner.prepare(target)
    with pytest.raises(ValueError, match='resident history'):
        owner.prepare(previous=target)
    updates = owner.prepare(speed=0.25)
    assert not updates.keys() & set(resident.BINDING.writes)
    equal(updates['controls'][..., :-1, 11], 0.25)
    equal(updates['supports'], owner.seed['supports'])


@pytest.mark.simulator
def test_grid_ownership(launch):
    xml = XML.replace('data="1"', 'data="2"').replace('data="5"', 'data="3"')
    kernel = _checked_program(Sim(xml, 1, 'sim')._model).steps[0].kernel
    args = tuple(np.zeros(shape, dtype) for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True))
    controls, diagnostics, _, new_ids, _, initial = args
    controls[..., 10] = 1.5
    diagnostics[..., 9] = 0.75
    diagnostics[..., 10] = 2.5
    new_ids[0, 0, 0, 7] = 1
    new_ids[1, 0, 1, 5] = 1
    initial[2, 0, 4, 0] = 0.25
    effective, committed, masks = launch(kernel, args)
    expected = controls.copy()
    expected[..., 10] = 0.75
    expected[1, 0, :3, 10] = 1.5
    expected[2, 0, 3:, 10] = 1.5
    equal(effective, expected)
    equal(committed, new_ids)
    equal(masks[..., 0], 1)
    equal(masks[..., 1], 0)
