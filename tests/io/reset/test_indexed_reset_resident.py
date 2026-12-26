"""Exercise resident plan binding and commits with opaque tensors and real indexed reset launches.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.io.reset.indexed_reset_step import static as contract
from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step as reference
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.io.reset import test_indexed_reset_step as cases


@pytest.fixture(scope='module')
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string(cases.XML))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv, device as _device, resident_plan as _resident_plan

    memory, launches = {}, []
    if request.param == 'trn2':
        compiler = compiled.fresh()
        compile_bir = compiler._compile_bir_to_neff

        def observe(graph, options, inputs):
            args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            return compile_bir(graph, replace(options, neuronx_cc_args=args), inputs)

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', observe)

    def store(array):
        handle = object()
        memory[handle] = array.copy()
        return SimpleNamespace(tensor_ref=handle, shape=array.shape, dtype=array.dtype)

    def allocate(name, tensor):
        return store(np.empty((128, *tensor.shape), tensor.dtype))

    def upload(array, name, transfers):
        assert name in ('rows', 'requests', 'options', 'overrides', 'initial')
        if name == 'initial':
            assert not array.any()
        return store(array.astype(np.int32))

    def compile_kernel(kernel):
        assert kernel.segment == contract.BINDING.segment
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        inputs = dict(zip(kernel.input_names, kernel.shapes, strict=True))
        outputs = dict(result=inputs['current'], selected=inputs['rows'], request_index=inputs['rows'])

        def metadata(shapes):
            return {name: SimpleNamespace(shape=shape, dtype=np.int32, size=4 * np.prod(shape))
                    for name, shape in shapes.items()}

        executable = SimpleNamespace(model_ref=kernel, input_tensors_info=metadata(inputs),
                                     output_tensors_info=metadata(outputs))
        return executable, {name: name for name in inputs}, {name: name for name in outputs}

    def execute(kernel, inputs, outputs):
        launches.append(kernel)
        args = [memory[inputs[name]] for name in kernel.input_names]
        if request.param == 'nki':
            results = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, results = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
        for name, value in zip(kernel.output_names, results, strict=True):
            memory[outputs[name]][:] = value

    session = SimpleNamespace(execute=execute)
    monkeypatch.setattr(_device, '_runtime', lambda: (None, session))
    monkeypatch.setattr(_device, '_compile', compile_kernel)
    monkeypatch.setattr(_device, '_upload_batch', upload)
    monkeypatch.setattr(_resident_plan, '_allocate', allocate)
    yield SimpleNamespace(store=store, memory=memory, session=session, launches=launches)
    assert launches


def _words(data, names):
    for name in names:
        array = np.ascontiguousarray(getattr(data, name))
        if array.itemsize < 4:
            array = array.astype(np.int32)
        yield name, array.reshape(data.nenv, -1).view(np.int32)


def _pack(backend, data, names):
    words = np.concatenate([value for _, value in _words(data, names)], axis=1)
    padded = np.pad(words, ((0, -data.nenv % 128), (0, 0)), constant_values=-77)
    return [backend.store(batch) for batch in padded.reshape(-1, 128, 1, 1, words.shape[1])]


def _read(backend, handles):
    return np.concatenate([backend.memory[item.tensor_ref] for item in handles])[:, 0, 0]


def _check(backend, model, data, ids, history=cases.HISTORY, current=None, **kwargs):
    from neuron_sim.io.reset.indexed_reset_step import kernel as indexed_reset_step
    from neuron_sim.io.reset import indexed_reset_resident as reset

    layout = tuple((name, getattr(data, name).shape[1:], getattr(data, name).dtype) for name in history)
    plan = reset.build(model, history=layout)
    assert plan.steps[0].target.function is indexed_reset_step.build(model, history=layout).function
    expected = reference(model, data, ids, history_fields=history, **kwargs)
    names = contract.FIELDS + history
    if current is None:
        current = _pack(backend, data, names)
    if 'initial' in kwargs:
        kwargs['initial'] = _pack(backend, kwargs['initial'], contract.STATE)
    before = _read(backend, current)
    bound = reset.bind(plan, data.nenv, current, ids, **kwargs)
    events = bound.run()
    assert [event['batch'] for event in events] == list(range(len(current)))
    tensors = bound.data.tensors
    actual = _read(backend, tensors['current'])
    offset = 0
    for name, words in _words(expected.data, names):
        stop = offset + words.shape[1]
        np.testing.assert_array_equal(actual[:data.nenv, offset:stop], words, err_msg=name)
        offset = stop
    assert offset == actual.shape[1]
    np.testing.assert_array_equal(_read(backend, current), before)
    assert (actual[data.nenv:] == -77).all()
    for name, fill in zip(contract.RECEIPT, (0, -1), strict=True):
        receipt = _read(backend, tensors[name]).ravel()
        np.testing.assert_array_equal(receipt[:data.nenv], getattr(expected, name))
        assert (receipt[data.nenv:] == fill).all()
    return expected.data, tensors['current']


@pytest.mark.simulator
@pytest.mark.parametrize('size,ids', [(1, []), (1, [0]), (7, [3]), (7, [6, 0]), (128, None),
                                      (129, [127, 128]), (257, [256, 0, 129, 128, 127])])
def test_selection(backend, model, size, ids):
    data = cases._dirty(model, size, np.float32)
    data.queued_step[:] += 2**56
    data.qvel[0].view(np.uint32)[:] = [0x80000000, 0x7fc12345]
    _check(backend, model, data, ids)


@pytest.mark.simulator
def test_duplicate_overrides(backend, model):
    data = cases._dirty(model, 129, np.float32)
    ids = [128, *range(128), 0, 128]
    values = np.arange(len(ids) * 2, dtype=np.float32).reshape(-1, 2)
    _check(backend, model, data, ids, keyframe=1, qpos=values, qvel=-values)


@pytest.mark.simulator
def test_fixed_and_warmstart(backend, model):
    data = cases._dirty(model, 7, np.float32)
    initial = cases._dirty(model, 7, np.float32)
    initial.qacc_warmstart[:] *= -3
    initial.qpos[:] += 17
    initial.efc_type[:] = -55
    initial.efc_id[:] = -66
    state, handles = _check(backend, model, data, [1, 3], initial=initial)
    np.testing.assert_array_equal(state.efc_type[3, :5], [0, 0, 1, 3, 3])
    np.testing.assert_array_equal(state.efc_id[3, :5], [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(state.qacc_warmstart[3], initial.qacc_warmstart[3])
    cases._round((mujoco.MjModel.from_xml_string(cases.XML), model), state, [3])
    _check(backend, model, state, [3], current=handles)


@pytest.mark.simulator
def test_partial_history(backend, model):
    data = cases._dirty(model, 129, np.float32)
    _check(backend, model, data, [128], ('ring', 'valid', 'source_step'), keyframe=1)


@pytest.mark.simulator
def test_mixed_layout(backend):
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body pos="1 2 3"><freejoint/><geom size=".1"/></body>
        <body><joint type="slide" range="-1 1"/><geom size=".1"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 3, np.float32)
    data.qpos[:] = -9
    data.qvel[:] = 19
    _check(backend, model, data, [2, 0], (), qvel=np.ones((2, model.nv), np.float32))


@pytest.mark.simulator
def test_reject_and_abort(backend, model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.reset import indexed_reset_resident as reset

    plan = reset.build(model)
    current = _pack(backend, cases._dirty(model, 129, np.float32), contract.FIELDS)
    for ids, error in [([-1], IndexError), ([129], IndexError), ([True, 1], ValueError),
                       ([0.5], ValueError), ([[1]], ValueError), ([0] * 257, _conv.CapacityError)]:
        with pytest.raises(error):
            reset.bind(plan, 129, current, ids)
    assert not backend.launches
    bound = reset.bind(plan, 129, current, [0, 128])
    launch = backend.session.execute

    def interrupt(*args):
        if backend.launches:
            raise RuntimeError('second batch')
        launch(*args)

    backend.session.execute = interrupt
    with pytest.raises(RuntimeError, match='second batch'):
        bound.run()
    assert not bound.data.written
    assert bound.data.tensors['current'] == current


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki'], indirect=True)
def test_large_batch(backend, model):
    data = cases._dirty(model, 2049, np.float32)
    _check(backend, model, data, np.array([2048, 127, 128, 1024, 0, 2048], np.uint64))


@pytest.mark.simulator
def test_nki_empty_batch_and_missing_handle(model):
    from neuron_sim.io.reset import indexed_reset_resident as reset

    plan = reset.build(model)
    empty = reset.bind(plan, 0, [])
    assert empty.run() == []
    with pytest.raises(ValueError, match='one resident handle'):
        reset.bind(plan, 129, [])
    with pytest.raises(TypeError, match='signed'):
        reset.build(model, history=(('source_step', (), np.uint32),))
    with pytest.raises(ValueError, match='conflicting'):
        reset.bind(plan, 0, [], initial=[], keyframe=0)
    with pytest.raises(TypeError, match='integer keyframe'):
        reset.bind(plan, 0, [], keyframe=False)
    with pytest.raises(ValueError, match='override'):
        reset.bind(plan, 0, [], qpos=np.ones((1, model.nq), np.float32))
