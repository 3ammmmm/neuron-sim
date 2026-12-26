"""Exercise Bound's real batch routing and swaps with simulated device storage."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.core import mpm_step_state as state
from tests.mpm.core.test_step_mpm_behaviour import _frame, _sim
from tests.mpm.core.test_step_mpm_behaviour import launches as launches
from tests.mpm.core.test_mpm_step_entry import _check, _reference, _scene

pytestmark = pytest.mark.simulator


def _tensor(array):
    return SimpleNamespace(tensor_ref=array, shape=array.shape, dtype=array.dtype)


def _compile(kernel):
    from neuron_sim.runtime import device as _device
    def metadata(names):
        return {name: SimpleNamespace(shape=(128, 1, *kernel.layout[name][0]),
                                      size=512 * int(np.prod(kernel.layout[name][0])),
                                      dtype=_device._physical_dtype(kernel.layout[name][1])) for name in names}

    executable = SimpleNamespace(model_ref=kernel, input_tensors_info=metadata(kernel.input_names),
                                 output_tensors_info=metadata(kernel.output_names))
    return executable, {name: name for name in kernel.input_names}, {name: name for name in kernel.output_names}


def _execute(kernel, inputs, outputs):
    args = [inputs[name].reshape(shape) for name, shape in zip(kernel.input_names, kernel.shapes, strict=True)]
    results = kernel.simulate_batch(*args)
    for name, result in zip(kernel.output_names, results, strict=True):
        np.copyto(outputs[name], result.reshape(outputs[name].shape), casting='no')


def _upload(layout, initial):
    from neuron_sim.runtime import device as _device
    data = _device.DeviceData(initial.nenv, np.float32, {}, {}, {})
    for name, shape in layout.shapes.items():
        if not all(shape):
            continue
        dtype = layout.dtypes[name]
        data.fields[name] = shape[1:], dtype
        data.tensors[name] = []
        for start in range(0, initial.nenv, 128):
            rows = np.arange(start, start + 128)
            rows[rows >= initial.nenv] = 0
            array = getattr(initial, name)[rows].astype(_device._physical_dtype(dtype))
            if name in state.CLEAR:
                array.fill(7)
            data.tensors[name].append(_tensor(array))
    return data


def _snapshot(data, initial):
    values = {name: np.concatenate([item.tensor_ref for item in batches])[:data.nenv].astype(data.fields[name][1])
              for name, batches in data.tensors.items()}
    return initial.replace(**values)


def _run(nenv, count, launches):
    from neuron_sim.runtime import device as _device
    from neuron_sim.mpm.core import mpm_resident
    from neuron_sim.mpm.core.mpm_step_entry import kernel as mpm_step_entry

    sim = _sim(nenv, count)
    layout, initial = _frame(sim)
    if nenv == 1:
        initial.particle_valid.fill(False)
    if nenv == 7:
        initial.particle_valid[-1] = True
        initial.particle_id[-1, 2] = 77
    layout.validate({name: getattr(initial, name) for name in layout.shapes}, layout.axes)
    data = _upload(layout, initial)
    runtime = SimpleNamespace(NrtpyTensor=lambda ref, shape, dtype, name: _tensor(ref.view(dtype).reshape(shape)))
    session = SimpleNamespace(allocate_tensor=lambda size, **kwargs: np.full(size, 255, np.uint8), execute=_execute)
    frames = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_device, '_runtime', lambda: (runtime, session))
        patch.setattr(_device, '_compile', _compile)
        bound = mpm_resident.bind(sim._model, data)
        leaf, = bound.program.steps
        assert leaf.kernel is mpm_step_entry.build(sim._model)
        assert tuple(leaf.inputs) == leaf.kernel.input_names
        assert set(leaf.inputs) == (set(layout.binding.reads) & data.fields.keys()) - set(mpm_step_entry.UNREAD)
        assert set(bound.program.commits) == set(layout.binding.writes) & data.fields.keys()
        assert not set(state.CLEAR).intersection(leaf.inputs)
        for _ in range(2):
            old = data.tensors.copy()
            before = len(launches)
            events = bound.run()
            assert len(launches) - before == len(events) == (nenv + 127) // 128
            assert data.written == bound.program.commits.keys()
            for name, version in bound.program.commits.items():
                assert bound.tensors(version) is old[name]
                assert data.tensors[name] is not old[name]
            frames.append(_snapshot(data, initial))
    return sim._model, layout, initial, frames


@pytest.fixture(scope='module')
def trajectory(launches):
    return _run(129, 3, launches)


def _compare(layout, actual, expected):
    for name in layout.read_only:
        assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
    _check(layout, actual, expected)


@pytest.mark.parametrize('index', [0, 1])
def test_same_input(trajectory, index):
    model, layout, initial, frames = trajectory
    previous = initial if index == 0 else frames[0]
    _compare(layout, frames[index], _reference(model, layout, previous))


@pytest.mark.parametrize(('nenv', 'count'), [(1, 1), (7, 3)])
def test_empty_and_full(launches, nenv, count):
    model, layout, previous, frames = _run(nenv, count, launches)
    for frame in frames:
        _compare(layout, frame, _reference(model, layout, previous))
        if nenv == 1:
            for name in state.GRID:
                assert_array_equal(getattr(frame, name), 0)
        previous = frame


def test_shared_nodes_and_crossing(trajectory):
    _, _, _, (first, second) = trajectory
    assert_array_equal(first.node_index[0, 0], first.node_index[0, 1])
    assert first.grid_mass[0].sum() == 2.75
    assert_array_equal(first.grid_mass[0, 8:], 0)
    assert (second.grid_mass[0, 8:] > 0).all()


def test_history_and_inactive(trajectory):
    _, _, initial, (first, second) = trajectory
    assert not second.neighbor_valid[0, 2].any()
    assert_array_equal(second.particle_velocity[0, 2], initial.particle_velocity[0, 2])
    assert not np.array_equal(first.deformation_gradient, second.deformation_gradient)
    assert not np.array_equal(first.piola, second.piola)
    assert_array_equal(second.plastic_ratio, initial.plastic_ratio)


@pytest.mark.parametrize('fault', ['grid_mass', 'grid_force', 'deformation_gradient', 'particle_id', 'plastic_ratio'])
def test_reject_fault(trajectory, fault):
    model, layout, _, (first, second) = trajectory
    expected = _reference(model, layout, first)
    wrong = getattr(first, fault)
    if fault in ('particle_id', 'plastic_ratio'):
        wrong = wrong[:, [1, 0, 2]]
    with pytest.raises(AssertionError, match=fault):
        _compare(layout, second.replace(**{fault: wrong}), expected)


@pytest.mark.usefixtures('launches')
def test_reject_fiber():
    from neuron_sim.mpm.core import mpm_resident

    model, _, _ = _scene(1, fiber=True)
    with pytest.raises(NotImplementedError, match='fiber'):
        mpm_resident.build(model)
