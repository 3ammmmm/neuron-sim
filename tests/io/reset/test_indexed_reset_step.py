"""Compare reset transactions to individual C resets and independent slot expectations, then exercise the same
physical reset ABI with NKI and compiled trn2 simulation.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.io.reset.indexed_reset_step import static as contract
from neuron_sim.io.reset.indexed_reset_step import reference as numpy_ref
from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step
from neuron_sim.types import make_data_class
from tests.support import compiled
from tests.support.chip_probe import resources

XML = '''
<mujoco>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body mocap="true" pos="1 2 3" quat="0 1 0 0"/>
    <body>
      <joint name="first" type="slide" ref=".25"/>
      <geom size=".1"/>
    </body>
    <body pos="1 0 0">
      <joint name="second" type="slide" ref="-.125" range="-.5 .5" frictionloss=".125"/>
      <geom size=".2"/>
    </body>
    <camera resolution="4 3"/>
  </worldbody>
  <equality><joint joint1="first"/><joint joint1="second" active="false"/></equality>
  <actuator><general joint="first" dyntype="filter" dynprm=".1"/></actuator>
  <sensor><jointpos joint="first"/></sensor>
  <keyframe><key/><key time="2.5" qpos=".5 -.25" qvel="3 -4" act=".375" ctrl="-2"
                       mpos="-1 3 2" mquat="0 0 1 0"/></keyframe>
</mujoco>'''
STATE = ('time', 'act', 'qpos', 'qvel', 'qacc_warmstart', 'eq_active', 'ctrl', 'mocap_pos',
         'mocap_quat', 'qfrc_applied', 'xfrc_applied')
HISTORY = ('ring', 'cursor', 'length', 'valid', 'queue', 'queued_step', 'observation', 'source_step')
Batch = make_data_class((*layout.table(None), *HISTORY, 'other_history'))


@pytest.fixture(scope='module')
def models():
    source = mujoco.MjModel.from_xml_string(XML)
    return source, loader.put_model(source)


def _dirty(model, size, dtype):
    data = loader.make_data(model, size, dtype)
    values = vars(data).copy()
    values.update(ring=np.empty((size, 3, 2), dtype), cursor=np.empty(size, np.int32),
                  length=np.empty(size, np.int32), valid=np.empty((size, 3), bool),
                  queue=np.empty((size, 2, 3, 1), dtype), queued_step=np.empty((size, 2, 3), np.int64),
                  observation=np.empty((size, 2, 1), dtype), source_step=np.empty((size, 2), np.int64),
                  other_history=np.empty((size, 4), dtype))
    for index, array in enumerate(values.values()):
        if isinstance(array, np.ndarray):
            array[:] = (np.arange(array.size).reshape(array.shape) + index + 3)
    values['pair_hit'][:] = False
    values['eq_active'][:] = [False, True]
    values['cursor'][:] %= 3
    values['length'][:] = 3
    return Batch(**values)


def _snapshot(data):
    return {name: value.copy() for name, value in vars(data).items() if isinstance(value, np.ndarray)}


def _check(data, expected):
    for name, values in expected.items():
        actual = getattr(data, name)
        assert actual.shape == values.shape and actual.dtype == values.dtype, name
        assert actual.tobytes() == values.tobytes(), name


def _round(models, data, ids, *, keyframe=None, overrides=(), sources=None):
    source, model = models
    requests = list(range(data.nenv) if ids is None else ids)
    values = {name: (np.arange(len(requests) * 2, dtype=data.dtype).reshape(-1, 2) + 1) * sign
              for name, sign in [('qpos', 1), ('qvel', -1)] if name in overrides}
    initial = None if sources is None else loader.put_data(source, sources, model, data.dtype)
    before = _snapshot(data)
    expected = _snapshot(data)
    winner = np.full(data.nenv, -1, np.intp)
    specs = layout.table(model)
    for index, env in enumerate(requests):
        winner[env] = index
        row = mujoco.MjData(source)
        if sources is not None:
            mujoco.mj_copyData(row, source, sources[env])
        elif keyframe is None:
            mujoco.mj_resetData(source, row)
        else:
            mujoco.mj_resetDataKeyframe(source, row, keyframe)
        for name, array in values.items():
            getattr(row, name)[:] = array[index]
        fresh = loader.put_data(source, [row], model, data.dtype)
        for name, spec in specs.items():
            if name in STATE:
                expected[name][env] = getattr(fresh, name)[0]
            elif spec.stage not in ('ray', 'raster'):
                expected[name][env] = spec.zero
        expected['efc_type'][env, :5] = [0, 0, 1, 3, 3]
        expected['efc_id'][env, :5] = [0, 1, 1, 1, 1]
        for name in HISTORY:
            expected[name][env] = -1 if name in ('source_step', 'queued_step') else 0

    original = _snapshot(initial) if initial is not None else None
    result = indexed_reset_step(model, data, ids, keyframe=keyframe, initial=initial, history_fields=HISTORY, **values)
    np.testing.assert_array_equal(result.selected, winner >= 0, strict=True)
    np.testing.assert_array_equal(result.request_index, winner, strict=True)
    _check(result.data, expected)
    _check(data, before)
    if initial is not None:
        _check(initial, original)
    return result.data


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size,ids,keyframe,overrides', [
    (0, None, None, ()), (1, [0], None, ()), (7, [], 1, ('qpos',)), (7, None, 1, ()),
    (7, [5, 0, 3], None, ('qvel',)), (7, [4, 1, 4, 2, 1], 1, ('qpos', 'qvel')),
    (129, np.array([128, 0, 127, 128], np.uint64), 1, ('qpos',)),
])
def test_reload(models, dtype, size, ids, keyframe, overrides):
    data = _dirty(models[1], size, dtype)
    assert data.efc_id.shape[1] > 5 and data.contact_geom.shape[1] > 0
    _round(models, data, ids, keyframe=keyframe, overrides=overrides)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_transactions(models, dtype):
    source, model = models
    rows = [mujoco.MjData(source) for _ in range(7)]
    for index, row in enumerate(rows, 1):
        row.time = index / 8
        row.act[:] = index / 16
        row.ctrl[:] = -index
        row.qpos[:] += index
        row.qvel[:] = index * 2
        row.qacc_warmstart[:] = index * 3
        row.xfrc_applied[:] = index * 4
        row.qfrc_applied[:] = index * 5
        row.eq_active[:] = [False, True]
        row.xpos[:] = -index
    first = _round(models, _dirty(model, 7, dtype), [6, 2, 0, 2], sources=rows, overrides=('qvel',))
    _round(models, first, [1, 6, 1], keyframe=1)


def test_history_opt_in(models):
    data = _dirty(models[1], 7, np.float32)
    result = indexed_reset_step(models[1], data, [2], history_fields=('ring', 'length'))
    for name in set(HISTORY) - {'ring', 'length'}:
        np.testing.assert_array_equal(getattr(result.data, name), getattr(data, name), strict=True)
    assert not result.data.ring[2].any() and not result.data.length[2]
    ports = contract.binding(('ring', 'length'))
    assert set(ports.writes) == set(contract.BINDING.writes) | {'ring', 'length'}
    assert set(STATE) == set(contract.STATE)
    assert not set(contract.DERIVED).intersection(STATE)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_constraints_or_history(dtype):
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body pos="2 3 4">
        <freejoint/><geom size=".125"/></body></worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 2, dtype)
    data.qpos[:] = -3
    data.time[:] = 1
    assert data.efc_type.shape == (2, 0)
    result = indexed_reset_step(model, data, [1])
    fresh = loader.put_data(source, [mujoco.MjData(source)], model, dtype)
    for name in STATE:
        np.testing.assert_array_equal(getattr(result.data, name)[1:], getattr(fresh, name), strict=True)
        np.testing.assert_array_equal(getattr(result.data, name)[:1], getattr(data, name)[:1], strict=True)


def test_reject_conflicting_or_malformed_source(models):
    model = models[1]
    data = _dirty(model, 7, np.float32)
    before = _snapshot(data)
    with pytest.raises(ValueError, match='alternative sources'):
        indexed_reset_step(model, data, [2], initial=data, keyframe=0)
    with pytest.raises(ValueError, match='initial qvel'):
        indexed_reset_step(model, data, [2], initial=data.replace(qvel=data.qvel[:, :1]))
    _check(data, before)


@pytest.mark.parametrize('ids,kwargs,error', [
    ([2, 7], {}, IndexError), ([-1], {}, IndexError), ([True, 2], {}, ValueError),
    ([[0]], {}, ValueError), ([1.5], {}, ValueError), ([1], {'keyframe': True}, TypeError),
    ([1], {'keyframe': 2}, IndexError), ([2, 2], {'qpos': np.ones((1, 2), np.float32)}, ValueError),
    ([1], {'qvel': np.ones((1, 2), np.float64)}, TypeError), ([0], {'history_fields': ('ctrl',)}, ValueError),
    ([1], {'history_fields': ('ring', 'ring')}, ValueError), ([1], {'history_fields': ('absent',)}, ValueError),
])
def test_atomic_rejection(models, ids, kwargs, error):
    data = _dirty(models[1], 7, np.float32)
    before = _snapshot(data)
    with pytest.raises(error):
        indexed_reset_step(models[1], data, ids, **kwargs)
    _check(data, before)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.reset.indexed_reset_step import kernel as device

    launches = []
    if request.param == 'trn2':
        compiler = compiled.fresh()
        original = compiler._compile_bir_to_neff

        def observe(graph, options, inputs):
            args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            return original(graph, replace(options, neuronx_cc_args=args), inputs)

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', observe)

    def launch(kernel, *args):
        launches.append(kernel)
        assert kernel.segment == contract.BINDING.segment
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            return _conv.Kernel.simulate_batch(kernel, *args)
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
        return outputs

    monkeypatch.setattr(device._ResetKernel, 'simulate_batch', launch)
    yield launches
    assert launches and all(kernel is launches[0] for kernel in launches)


def _kernel_check(model, data, ids, history=HISTORY, **kwargs):
    from neuron_sim.io.reset.indexed_reset_step import kernel as device

    before = _snapshot(data)
    inputs = {name: value.copy() for name, value in kwargs.items() if isinstance(value, np.ndarray)}
    if 'initial' in kwargs:
        saved = _snapshot(kwargs['initial'])
    expected = numpy_ref.indexed_reset_step(model, data, ids, history_fields=history, **kwargs)
    actual = device.indexed_reset_step(model, data, ids, history_fields=history, **kwargs)
    np.testing.assert_array_equal(actual.request_index, expected.request_index, strict=True)
    np.testing.assert_array_equal(actual.selected, expected.selected, strict=True)
    _check(actual.data, _snapshot(expected.data))
    _check(data, before)
    for name, value in inputs.items():
        assert kwargs[name].tobytes() == value.tobytes()
    if 'initial' in kwargs:
        _check(kwargs['initial'], saved)
    for name in before.keys() - set(contract.FIELDS) - set(history):
        assert getattr(actual.data, name) is getattr(data, name)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('size, ids, keyframe, overrides', [
    (1, [0], None, ()), (7, [], 1, ('qvel',)), (7, None, 0, ()),
    (7, [6, 1, 6, 2, 1], 1, ('qpos', 'qvel')), (128, [127, 0], None, ('qpos',)),
    (129, np.array([128, 127, 0, 128], np.uint64), 1, ('qvel',)),
    (129, [0, 127, 0], None, ()), (129, [128], 1, ()),
])
def test_reset(backend, models, size, ids, keyframe, overrides):
    data = _dirty(models[1], size, np.float32)
    expected = _round(models, data, ids, keyframe=keyframe, overrides=overrides)
    values = {name: np.arange(1, 2 * len(ids) + 1, dtype=np.float32).reshape(-1, 2) * sign
              for name, sign in [('qpos', 1), ('qvel', -1)] if name in overrides}
    result = _kernel_check(models[1], data, ids, keyframe=keyframe, **values)
    _check(result.data, _snapshot(expected))
    assert len(backend) == (size + 127) // 128
    binding = contract.binding(HISTORY)
    assert (backend[0].reads, backend[0].writes) == (binding.reads, binding.writes)


@pytest.mark.simulator
def test_switch_sources_first_frame(backend, models):
    from neuron_sim.sensors.observation.observation_history import kernel as observation_history

    source, model = models
    data = _dirty(model, 7, np.float32)
    rows = [mujoco.MjData(source) for _ in range(7)]
    for index, row in enumerate(rows, 1):
        row.qpos[:] = index
        row.qvel[:] = -index
        row.time = index / 8
        row.qacc_warmstart[:] = index + 1
        row.xfrc_applied[:] = index + 2
        row.ctrl[:] = -index
    initial = loader.put_data(source, rows, model, np.float32)
    expected = _round(models, data, [6, 1, 6], sources=rows)
    initial.xpos[:] = 88
    state = _kernel_check(model, data, [6, 1, 6], initial=initial).data
    _check(state, _snapshot(expected))
    state = _kernel_check(model, state, [1, 4], keyframe=1).data
    state = _kernel_check(model, state, []).data
    state = _kernel_check(model, state, [4]).data
    assert len(backend) == 4
    frame = observation_history.observation_history(state.qpos, state.ring, state.cursor, state.length, [0, 1, 2])
    for index in (1, 4, 6):
        np.testing.assert_array_equal(frame.valid[index], [True, False, False])
        np.testing.assert_array_equal(frame.view[index, 0], state.qpos[index])
        assert frame.length[index] == frame.cursor[index] == 1
    assert frame.valid[0].all()


@pytest.mark.simulator
def test_last_request_across_128(backend, models):
    model = models[1]
    data = _dirty(model, 129, np.float32)
    ids = [128, *range(128), 128, 0]
    values = np.arange(len(ids) * 2, dtype=np.float32).reshape(-1, 2)
    result = _kernel_check(model, data, ids, qpos=values, qvel=-values, initial=data)
    assert result.selected.all()
    np.testing.assert_array_equal(result.request_index[[0, 127, 128]], [130, 128, 129])


@pytest.mark.simulator
def test_unselected_bits_and_partial_history(backend, models):
    model = models[1]
    data = _dirty(model, 129, np.float32)
    data.qpos[0].view(np.uint32)[:] = [0x80000000, 0x7FC13579]
    data.qvel[127].view(np.uint32)[:] = [1, 0xFF800000]
    data.flags[:] = -2147483647
    data.queued_step[:] += 2**58
    data.source_step[:] += 2**56
    values = np.array([[0x80000000, 0x7FC12345]], np.uint32).view(np.float32)
    result = _kernel_check(model, data, [128], ('queued_step', 'ring', 'valid'), qpos=values)
    assert (result.data.queued_step[128] == -1).all()
    assert result.data.source_step is data.source_step


@pytest.mark.simulator
def test_free_joint_without_constraints(backend):
    from neuron_sim.io.reset.indexed_reset_step import kernel as device

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body pos="3 2 1">
        <freejoint/><geom size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(source)
    data = loader.make_data(model, 3, np.float32)
    data.qpos[:] = -1
    assert device.BINDING is numpy_ref.BINDING is contract.BINDING
    assert data.efc_id.shape == (3, 0)
    actual = device.build(model).simulate(data)
    _check(actual, _snapshot(numpy_ref.indexed_reset_step(model, data).data))
    assert backend[0] is device.build(model)


@pytest.mark.simulator
def test_nki_rejections_and_empty_batch(models, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.reset.indexed_reset_step import kernel as device

    model = models[1]
    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', lambda *args: pytest.fail('unexpected launch'))
    _kernel_check(model, _dirty(model, 0, np.float32), None)
    with pytest.raises(TypeError):
        device.indexed_reset_step(model, _dirty(model, 1, np.float64))
    data = _dirty(model, 7, np.float32)
    before = _snapshot(data)
    for ids, kwargs, error in [([1, 7], {}, IndexError), ([False, 1], {}, ValueError),
                               ([2], {'initial': data, 'keyframe': 1}, ValueError),
                               ([1], {'qvel': np.zeros((1, 2))}, TypeError),
                               ([2, 2], {'qpos': data.qpos[:1]}, ValueError),
                               ([2], {'history_fields': ('flags',)}, ValueError),
                               ([1], {'initial': data.replace(qvel=data.qvel[:, :1])}, ValueError)]:
        with pytest.raises(error):
            device.indexed_reset_step(model, data, ids, **kwargs)
    _check(data, before)
