"""Exercise the resident port maps at the physical simulator boundary.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.constraint.maximal.supported_loop_step import reference as numpy_ref
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from tests.constraint.maximal.test_loop_step_reference import PATHS
from tests.constraint.maximal.test_maximal_loop_step import _check
from tests.constraint.maximal.test_supported_loop_step import _attach, _compiled
from tests.constraint.maximal.test_supported_loop_step import IDS, RESIDENT, _feed, _rotate, _setup, _state
from tests.support.cases import loop_step_reference as bars


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    def run(model, data, program):
        before = {name: value.tobytes() for name, value in vars(data).items() if isinstance(value, np.ndarray)}
        expected = numpy_ref.run(model, data)
        leaf, = program.steps
        kernel = leaf.kernel
        assert kernel.segment == schema.SEGMENT and kernel.G == 1
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert leaf.inputs == {name: name for name in schema.BINDING.reads}
        assert leaf.outputs == program.commits and program.commits.keys() == set(schema.BINDING.writes)
        assert len(set(program.slots.values())) == len(schema.BINDING.writes)
        assert not program.slots.keys() & leaf.inputs.keys()
        source = SimpleNamespace(nenv=data.nenv, **{port: getattr(data, value) for port, value in leaf.inputs.items()})
        chunks = []
        for args in kernel.batches(source):
            if request.param == 'nki':
                with simulator_only():
                    chunks.append(kernel.simulate_batch(*args))
            else:
                chunks.append(_compiled(tmp_path_factory)(kernel, *args))
        storage = {}
        for port, parts in zip(kernel.output_names, zip(*chunks, strict=True), strict=True):
            value = leaf.outputs[port]
            spec = program.specs[value]
            physical = np.concatenate(parts).reshape(128 * len(chunks), *spec.shape)
            assert physical.dtype == spec.dtype
            equal(physical[data.nenv:], np.broadcast_to(physical[0], physical[data.nenv:].shape))
            storage[program.slots[value]] = physical[:data.nenv]
        updates = {}
        for name, value in program.commits.items():
            array = storage[program.slots[value]]
            dtype = getattr(data, name).dtype
            if dtype == np.bool_:
                assert np.isin(array, (0, 1)).all()
            updates[name] = array.astype(dtype, copy=False)
        result = data.replace(**updates)
        for name, original in before.items():
            assert getattr(data, name).tobytes() == original, name
            if name not in schema.BINDING.writes:
                assert getattr(result, name).tobytes() == original, name
        _check(result, expected, schema.BINDING.writes)
        fixed = data.loop_fixed | data.loop_kinematic | ~result.loop_active.any(axis=1)[:, None]
        for initial, final in zip(_state(data), _state(result), strict=True):
            assert initial[fixed].tobytes() == final[fixed].tobytes()
        return result

    return run


@pytest.fixture(scope='module')
def sequence(execute):
    from neuron_sim.constraint.maximal import closed_loop_resident as loop

    model, data = _attach(*_setup(np.float32, 4, (2, 3)))
    program = loop.build(model)
    previous = bars.initial_state(np.float32, 4)
    frames = []
    for number, indices in enumerate(([1, 0, 2, 3], [0, 1, 3, 2], [1, 3, 0, 2]), 1):
        frame = bars.loop_step(previous, number, PATHS[indices])
        incoming = _feed(data, frame.free, frame.valid)
        data = execute(model, incoming, program)
        frames.append((incoming, data))
        previous = _state(data)
    return model, frames


@pytest.mark.parametrize('number', range(3))
def test_transition(sequence, number):
    _, frames = sequence
    entry, result = frames[number]
    enabled = entry.loop_enabled
    equal(result.loop_active, enabled)
    equal(result.loop_cycle, enabled & enabled[:, 2:].any(axis=1, keepdims=True))
    equal(result.loop_closure, enabled & ~RESIDENT)
    equal(result.loop_history_id, np.where(enabled, IDS, -1))
    equal(result.loop_history_body_id, np.where(enabled[..., None], bars.EDGES, -1))
    for history in (result.loop_position_history, result.loop_velocity_history):
        assert not history.swapaxes(1, 2)[~enabled].view('u4').any()
        assert np.any(history[:, 0] != history[:, -1])
    assert result.loop_impulse[~enabled[:, 2:].any(axis=1), :2].any()


@pytest.mark.parametrize('fault', ['omit_support', 'repeat_closure', 'stale_pose', 'foreign_history'])
def test_faults(sequence, fault):
    model, frames = sequence
    entry, result = frames[1]
    expected = numpy_ref.run(model, entry)
    if fault == 'omit_support':
        broken = numpy_ref.run(model, entry.replace(loop_resident=np.zeros_like(entry.loop_resident)))
    elif fault == 'repeat_closure':
        broken = numpy_ref.run(model, result.replace(loop_enabled=result.loop_closure,
                                                     loop_resident=result.loop_closure))
    elif fault == 'stale_pose':
        old = frames[0][1]
        broken = numpy_ref.run(model, entry.replace(loop_xpos=old.loop_xpos, loop_xquat=old.loop_xquat))
    else:
        broken = result.replace(loop_velocity_history=np.roll(result.loop_velocity_history, 1, axis=0))
    names = ('loop_velocity_history',) if fault == 'foreign_history' else ('loop_xpos', 'loop_xquat')
    with pytest.raises(AssertionError):
        _check(broken, expected, names)


@pytest.fixture(scope='module', params=[1, 128, 129])
def mixed(request, execute):
    from neuron_sim.constraint.maximal import closed_loop_resident as loop

    count = request.param
    order = [3, 1, 0, 2]
    graph, data = _setup(np.float32, count, (2, 3), order)
    frame = bars.loop_step(bars.initial_state(np.float32, count), 1, PATHS[np.arange(count) % 4])
    enabled = (np.arange(count)[:, None] & (1 << np.arange(4))) != 0
    enabled[-1] = True
    data = _feed(data, _rotate(frame.free), enabled[:, order])
    data.loop_local_anchor[~data.loop_enabled] = np.nan
    data.loop_position_history.fill(np.nan)
    data.loop_velocity_history.fill(np.nan)
    if count == 129:
        data.loop_xpos[128, 1, 0] += np.float32(.03125)
        data.loop_velocity[128, 2, 2] -= np.float32(.125)
    if count > 1:
        data.loop_fixed[31, 1:] = True
        data.loop_resident[32:48] = [True, False, False, False]
        data.loop_resident[48:64] = False
    model, entry = _attach(graph, data)
    return entry, execute(model, entry, loop.build(model)), order


def test_boundary(mixed):
    entry, result, _ = mixed
    assert result.loop_active[-1].all()
    assert np.any(result.loop_xquat[-1] != entry.loop_xquat[-1])
    assert np.any(result.loop_velocity[-1] != entry.loop_velocity[-1])
    if entry.nenv > 1:
        assert not result.loop_active[0].any()
        assert result.loop_no_response[31].all() and not result.loop_impulse[31].any()
        equal(result.loop_active[40], [True, False, False, False])
        assert not result.loop_active[51].any()


@pytest.mark.parametrize('field', ['loop_cycle', 'loop_active', 'loop_closure'])
def test_topology(mixed, field):
    entry, result, order = mixed
    enabled = entry.loop_enabled[:, np.argsort(order)]
    triangle = enabled[:, :2].all(axis=1) & enabled[:, 2:].any(axis=1)
    cycle = enabled & np.column_stack((triangle, triangle, triangle | enabled[:, 3], triangle | enabled[:, 2]))
    closure = cycle & np.column_stack((np.zeros_like(enabled[:, :2]), triangle, enabled[:, 3]))
    active = cycle[:, order] | (entry.loop_resident & entry.loop_enabled)
    expected = {'loop_cycle': cycle[:, order], 'loop_active': active, 'loop_closure': closure[:, order]}
    equal(getattr(result, field), expected[field])


@pytest.mark.simulator
def test_child_contract(sequence, monkeypatch):
    from neuron_sim.constraint.maximal import closed_loop_resident as loop
    from neuron_sim.runtime import resident_plan as _resident_plan

    model, _ = sequence
    child = loop.plan(model)
    assert child.inputs.keys() == set(schema.BINDING.reads)
    assert child.outputs.keys() == set(schema.BINDING.writes)
    stage, = child.steps
    assert isinstance(stage, _resident_plan.Stage)
    assert not {'xpos', 'xquat', 'qpos', 'qvel', 'time'} & (stage.inputs.keys() | stage.outputs.keys())
    with pytest.raises(ValueError, match='G=1'):
        loop.build(model, G=2)
    kernel = stage.target
    kernel.output_names = ('xpos', *kernel.output_names[1:])
    monkeypatch.setattr(loop.supported_loop_step, 'build', lambda model, G: kernel)
    with pytest.raises(ValueError, match='physical loop ports'):
        loop.build(model)
