"""Run the resident scheduler with host-backed handles and actual physical NKI leaves."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients
from tests.fem.core.test_step_fem_behaviour import _bits, _case, _check, _ratio, _replay, _snapshot, _start
from tests.support import compiled


def _handle(array):
    return SimpleNamespace(shape=array.shape, dtype=array.dtype, tensor_ref=array)


def _pack(array):
    from neuron_sim.runtime import device as _device

    chunks = []
    for start in range(0, len(array), 128):
        rows = np.arange(start, start + 128)
        rows[rows >= len(array)] = 0
        chunks.append(_handle(array[rows].astype(_device._physical_dtype(array.dtype))))
    return chunks


def _device_data(before):
    from neuron_sim.runtime import device as _device

    data = _device.DeviceData(before.nenv, before.dtype, {}, {}, {})
    for field in state.FIELDS:
        array = getattr(before, field.name)
        data.fields[field.name] = array.shape[1:], array.dtype
        data.tensors[field.name] = _pack(array)
    return data


def _read(data):
    return state.FemData(data.nenv, data.dtype, **{
        name: np.concatenate([handle.tensor_ref for handle in data.tensors[name]])[:data.nenv].astype(dtype)
        for name, (_, dtype) in data.fields.items()})


def _check_workspace(bound, mesh, before):
    for name, field in (('gradient', before.position), ('gradient_rate', before.velocity)):
        handles = bound.tensors('deform/' + name)
        actual = np.concatenate([handle.tensor_ref for handle in handles])[:before.nenv]
        expected, _, _ = tet_gradients(mesh.reference, mesh.tets, field)
        expected[~before.valid] = 0
        assert_array_equal(actual[~before.valid], 0)
        got = SimpleNamespace(**{name: actual})
        want = SimpleNamespace(**{name: expected})
        _, ratio = _ratio(got, want, (name,))
        assert ratio <= 1, (name, ratio)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def runtime(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv, device as _device, resident_plan as _resident_plan
    from tests.support.kernel_contract_checks import simulator_only

    calls = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        tools = compiled.namespace()

    def execute(kernel, inputs, outputs):
        calls.append(kernel.segment)
        args = [inputs[key].reshape(shape) for key, shape in zip(kernel.reads, kernel.shapes, strict=True)]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with simulator_only():
                results = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            path, results = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            counts = tools['instruction_counts'](folder)
            assert Path(path).stat().st_size and counts['TENSOR_TENSOR'] > 0
        for key, result in zip(kernel.writes, results, strict=True):
            assert result.dtype == outputs[key].dtype
            outputs[key][:] = result.reshape(outputs[key].shape)

    def prepare(step, specs):
        kernel = step.kernel
        return (SimpleNamespace(model_ref=kernel), {key: key for key in kernel.reads},
                {key: key for key in kernel.writes})

    def allocate(name, spec):
        return _handle(np.full((128, *spec.shape), np.nan, spec.dtype))

    monkeypatch.setattr(_device, '_runtime', lambda: (None, SimpleNamespace(execute=execute)))
    monkeypatch.setattr(_resident_plan, '_compile', prepare)
    monkeypatch.setattr(_resident_plan, '_allocate', allocate)
    return calls


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count'), [
    ('shared', 1), ('unload', 1), ('switch', 7), ('tail', 129), ('fixed', 5), ('zero_dt', 3),
    ('inactive', 7), ('rest', 1), ('material', 4), ('reverse', 9), ('density', 7), ('nonuniform', 6),
])
def test_frames(runtime, case, count):
    from neuron_sim.fem.core import fem_resident, fem_step_entry

    mesh, initial = _case(count)
    for name in state.SCRATCH + ('inv_mass',):
        getattr(initial, name).fill(73)
    if case == 'fixed':
        initial.fixed[:] = True
    elif case == 'tail':
        initial.valid[-1] = True
        initial.acceleration[-1, :, 0] = 3
    elif case == 'zero_dt':
        initial.dt[:, 1::2] = -0.
    elif case == 'inactive':
        initial.valid[:] = False
        initial.density[:] = np.nan
    elif case == 'rest':
        initial.position[:] = mesh.reference
        initial.velocity.fill(0)
        initial.acceleration.fill(0)
    elif case == 'material':
        mesh.material_index[:] = 1
        mesh.material_id[:] = mesh.material_key[1]
    elif case == 'reverse':
        mesh.tets[:] = mesh.tets[:, [2, 1, 0, 3]]
    elif case == 'density':
        initial.density[::2, 1] = 0
    elif case == 'nonuniform':
        initial.acceleration[:, :, 0] = np.arange(mesh.nnode) / 8
        initial.valid[::2, 1] = False
    sim = _start(mesh, initial, False)
    data = _device_data(_snapshot(sim))
    bound = fem_resident.bind(sim._model, data)
    program = bound.program
    assert program is fem_resident.build(sim._model)
    assert program.specs.keys() - program.slots.keys() == set(fem_step_entry.BINDING.reads)
    assert tuple(program.commits) == fem_step_entry.BINDING.writes
    assert program.slots.keys() - set(program.commits.values()) == {'deform/gradient', 'deform/gradient_rate'}
    assert len(set(program.slots.values())) == len(program.slots)
    assert [leaf.path for leaf in program.steps] == ['deform', 'material', 'reduce', 'advance']
    frames = {'unload': 4, 'switch': 3}.get(case, 1)
    trajectory = _snapshot(sim)
    for frame in range(frames):
        if case == 'unload' and frame == 2:
            data.tensors['acceleration'] = _pack(np.zeros_like(initial.acceleration))
        if case == 'switch' and frame:
            data.tensors['valid'] = _pack(~initial.valid if frame == 1 else initial.valid)
        before = _read(data)
        old = data.tensors.copy()
        launches = bound.run()
        assert [(record['path'], record['batch']) for record in launches] == [
            (leaf.path, batch) for leaf in program.steps for batch in range((count + 127) // 128)]
        assert runtime[-len(launches):] == ['fem_' + record['path'] for record in launches]
        assert data.written == program.commits.keys()
        for key, handles in old.items():
            assert (handles is not data.tensors[key]) == (key in program.commits)
        actual = _read(data)
        _check(mesh, before, actual, False)
        _check_workspace(bound, mesh, before)
        if frames > 1:
            trajectory = _replay(mesh, trajectory.replace(valid=before.valid, acceleration=before.acceleration), False)
            _ratio(actual, trajectory, state.BINDING.writes)
        if case == 'unload' and frame >= 2:
            assert_array_equal(actual.nodal_load, 0)
            assert actual.internal_force.any()
        if case == 'shared':
            assert np.all(np.any(actual.elastic_force[0] != 0, axis=(1, 2)))
            assert actual.reaction.any()
            assert not np.array_equal(actual.position, before.position)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['omit', 'double', 'fixed', 'stale'])
def test_detect_fault(runtime, monkeypatch, fault):
    from neuron_sim.fem.core import fem_resident

    mesh, initial = _case(1)
    sim = _start(mesh, initial, False)
    data = _device_data(_snapshot(sim))
    original = fem_resident._reduce

    def broken(cx, tets, *args):
        outputs = original(cx, tets, *args)
        local = cx.binary('add', args[0], args[1])
        for corner, node in enumerate(tets[1]):
            target = outputs[-2].rows(int(node), 1)
            cx.issue('sub' if fault == 'omit' else 'add', target, target, local.rows(1, 1).cols(3 * corner, 3))
        return outputs

    if fault in ('omit', 'double'):
        monkeypatch.setattr(fem_resident, '_reduce', broken)
    bound = fem_resident.bind(sim._model, data)
    if fault == 'stale':
        stale = data.tensors['position']
        bound.run()
    before = _read(data)
    if fault == 'fixed':
        data.tensors['fixed'] = _pack(np.zeros_like(initial.fixed))
    if fault == 'stale':
        data.tensors['position'] = stale
    bound.run()
    actual = _read(data).replace(fixed=before.fixed)
    with pytest.raises(AssertionError):
        _check(mesh, before, actual, False)


@pytest.mark.simulator
def test_stage_live_peaks():
    """Each stage frees tiles at their last use and copies outputs out as soon as they are final (words per
    partition before: deform 40 T + 6 N, material 126 T, advance 26 N)."""
    from neuron_sim.fem.core import fem_resident

    mesh, initial = _case(1)
    program = fem_resident.build(_start(mesh, initial, False)._model)
    count, nodes = mesh.ntet, mesh.nnode
    words = {'deform': 31 * count + 6 * nodes, 'material': 57 * count,
             'reduce': max(52 * count + 5 * nodes, 50 * count + 9 * nodes, 39 * count + 12 * nodes),
             'advance': 19 * nodes}
    before = {'deform': 40 * count + 6 * nodes, 'material': 126 * count, 'advance': 26 * nodes}
    for leaf in program.steps:
        assert 0 < leaf.kernel.live_peak <= 4 * words[leaf.path], leaf.path
        if leaf.path in before:
            assert leaf.kernel.live_peak < 4 * before[leaf.path], leaf.path


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['shared', 'nonuniform'])
def test_early_copies_are_bit_exact(runtime, monkeypatch, case):
    """Early releases and early copies give the bits of a build that never reuses a slot and copies every output
    after the last operation."""
    from neuron_sim.fem.core import fem_resident, fem_step_entry
    from neuron_sim.runtime import conv as _conv

    def frame():
        mesh, initial = _case(7)
        if case == 'nonuniform':
            initial.acceleration[:, :, 0] = np.arange(mesh.nnode) / 8
            initial.valid[::2, 1] = False
        sim = _start(mesh, initial, False)
        data = _device_data(_snapshot(sim))
        fem_resident.bind(sim._model, data).run()
        return _read(data)

    trimmed = frame()
    execute = fem_step_entry._execute

    def at_end(slots, ops, shapes, dtypes, copies, writes):
        return execute(slots, ops, shapes, dtypes, tuple((name, slot, len(ops)) for name, slot, _ in copies), writes)

    with monkeypatch.context() as patch:
        patch.setattr(_conv.Context, 'release', lambda self, tile: None)
        patch.setattr(fem_step_entry, '_execute', at_end)
        kept = frame()
    for name in fem_step_entry.BINDING.writes:
        _bits(getattr(trimmed, name), getattr(kept, name), name)
