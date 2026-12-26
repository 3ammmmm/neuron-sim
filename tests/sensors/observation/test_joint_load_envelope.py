"""Independent episode traces and exact boundary examples for mechanical loads.

Exercise the same runtime histories on NKI and the compiled trn2 program.
"""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sensors.observation.joint_load_envelope.reference import joint_load_envelope
from neuron_sim.types import Model, Option
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _sample(force, positive, negative, valid):
    limit = float(negative if force < 0 else positive)
    if not valid or not limit:
        return 0., 0.
    magnitude = abs(float(force))
    return magnitude / limit, max(0., magnitude - limit)


def _summary(trace):
    duration = 0.
    for step, _, _, excess in trace:
        duration = duration + step if excess else 0.
    _, stamp, peak, _ = max(trace, key=lambda item: item[2])
    return *trace[-1][2:], duration, peak, stamp if peak else 0.


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_episode_traces(dtype, nenv):
    rng = np.random.default_rng(76)
    positive = np.array([1.2, 3, 0, 4.7, 6], dtype)
    negative = np.array([4, 0, 1.7, 2, 3.5], dtype)
    traces = [[[] for _ in range(8)] for _ in range(nenv)]
    times = np.zeros(nenv)
    state = None
    worst = 0.
    for frame in range(12):
        load = rng.uniform(-9, 9, (nenv, 5)).astype(dtype)
        valid = rng.random(load.shape) > .2
        load[~valid] = np.nan
        dt = rng.uniform(.001, .15, nenv).astype(dtype)
        ids = np.flatnonzero((np.arange(nenv) + frame) % 5 == 3)
        for field in (load, positive, negative, valid, dt, ids):
            field.flags.writeable = False
        state = joint_load_envelope(load, positive, negative, [0, 1, 4], dt, valid=valid, reset_ids=ids, state=state)
        for field in (state.time, *state.dof, *state.joint):
            assert field.dtype == dtype
            field.flags.writeable = False
        expected = np.empty((nenv, 8, 5))
        for env in range(nenv):
            if env in ids:
                times[env] = 0
                traces[env] = [[] for _ in range(8)]
            times[env] += float(dt[env])
            axes = [_sample(*args) for args in zip(load[env], positive, negative, valid[env], strict=True)]
            middle = tuple(map(max, zip(*axes[1:4], strict=True)))
            for index, sample in enumerate([*axes, axes[0], middle, axes[4]]):
                history = traces[env][index]
                history.append((float(dt[env]), times[env], *sample))
                expected[env, index] = _summary(history)
        for actual, reference in ((state.time, times), (np.stack(state.dof, -1), expected[:, :5]),
                                  (np.stack(state.joint, -1), expected[:, 5:])):
            assert actual.shape == reference.shape
            np.testing.assert_array_equal(actual[reference == 0], 0)
            if dtype == np.float64:
                np.testing.assert_array_equal(actual, reference)
            else:
                ratio = abs(actual - reference) / ((abs(reference) + 1) * (16 * np.finfo(np.float32).eps))
                assert np.all(ratio <= 1)
                worst = max(worst, ratio.max())


def test_reversal_ties_and_interruption(dtype):
    state = None
    for force, dt, expected in [
        (4, .25, [2, 2, .25, 2, .25]),
        (-16, .5, [2, 8, .75, 2, .25]),
        (-8, .125, [1, 0, 0, 2, .25]),
        (6, .25, [3, 4, .25, 3, 1.125]),
        (0, .5, [0, 0, 0, 3, 1.125]),
    ]:
        state = joint_load_envelope(np.array([[force]], dtype), np.array([2], dtype), np.array([8], dtype),
                                    [0], dt, state=state)
        for view in (state.dof, state.joint):
            np.testing.assert_array_equal(np.stack(view)[:, 0, 0], expected)


def test_axis_handoff_and_separate_maxima(dtype):
    limits = np.array([1, 10, 3], dtype)
    first = joint_load_envelope(np.array([[3, 15, 0]], dtype), limits, limits, [0], .25)
    second = joint_load_envelope(np.array([[0, -30, 9]], dtype), limits, limits, [0], .5, state=first)
    np.testing.assert_array_equal(np.stack(first.joint)[:, 0, 0], [3, 5, .25, 3, .25])
    np.testing.assert_array_equal(np.stack(second.joint)[:, 0, 0], [3, 20, .75, 3, .25])
    np.testing.assert_array_equal(second.dof.duration, [[0, .75, .5]])
    np.testing.assert_array_equal(second.dof.peak_time, [[.25, .75, .75]])


def test_reset_does_not_inherit_peak(dtype):
    limits = np.ones(2, dtype)
    old = joint_load_envelope(np.full((3, 2), 9, dtype), limits, limits, [0], .5)
    load = np.array([[0, 0], [2, 3], [.5, 2]], dtype)
    new = joint_load_envelope(load, limits, limits, [0], .25, state=old, reset_ids=[2, 0, 2])
    np.testing.assert_array_equal(new.time, [.25, .75, .25])
    np.testing.assert_array_equal(new.dof.peak, [[0, 0], [9, 9], [.5, 2]])
    np.testing.assert_array_equal(new.dof.peak_time, [[0, 0], [.5, .5], [.25, .25]])
    np.testing.assert_array_equal(new.joint.peak, [[0], [9], [2]])
    np.testing.assert_array_equal(new.joint.peak_time, [[0], [.5], [.25]])
    np.testing.assert_array_equal(new.joint.duration, [[0], [.75], [.25]])


def test_disabled_and_invalid_break_streak(dtype):
    positive = np.array([0, 1, 1], dtype)
    negative = np.array([1, 0, 1], dtype)
    old = joint_load_envelope(np.array([[-2, 3, 4]], dtype), positive, negative, [0], 1)
    with np.errstate(all='raise'):
        new = joint_load_envelope(np.array([[20, -30, np.inf]], dtype), positive, negative, [0], 1,
                                  valid=[True, True, False], state=old)
    for view, previous in ((new.dof, old.dof), (new.joint, old.joint)):
        np.testing.assert_array_equal(np.stack(view[:3]), 0)
        np.testing.assert_array_equal(view.peak, previous.peak)
        np.testing.assert_array_equal(view.peak_time, previous.peak_time)


def test_reference_no_axes(dtype):
    empty = np.empty(0, dtype)
    result = joint_load_envelope(np.empty((7, 0), dtype), empty, empty, [], .5)
    assert all(field.shape == (7, 0) for field in (*result.dof, *result.joint))
    np.testing.assert_array_equal(result.time, .5)


@pytest.mark.parametrize('change', [dict(dt=0), dict(dt=np.nan), dict(jnt_dofadr=[0, 0]),
                                    dict(jnt_dofadr=[1]), dict(valid=1), dict(negative=np.array([-1.])),
                                    dict(positive=np.ones(1, np.float32)), dict(load=np.array([[np.inf]]))])
def test_bad_inputs(change):
    inputs = dict(load=np.ones((1, 1)), positive=np.ones(1), negative=np.ones(1), jnt_dofadr=[0], dt=1)
    with pytest.raises(ValueError):
        joint_load_envelope(**(inputs | change))


@pytest.fixture(params=['nki', 'trn2'])
def execute(request, tmp_path):
    launches = count()
    if request.param == 'trn2':
        compiler = compiled_support.fresh()

    def run(model, data):
        from neuron_sim.runtime import conv as _conv
        from neuron_sim.sensors.observation.joint_load_envelope import kernel as envelope
        from tests.support import kernel_contract_checks as _testing
        segment = envelope.BINDING.segment
        batches = (data.nenv + 127) // 128
        kernel = envelope.build(model)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            witness = patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch)
            with _testing.simulator_only(), witness as launch:
                result, info = _conv.run_segment(model, data, segment)
            assert launch.call_count == batches
            assert info['executed'] == 'simulator'
            assert info['kernel_module'] == ops.label('joint_load_envelope', 'kernel')
            assert info['instructions']['DMA'] == batches * (29 if model.nv else 5)
            return result

        def compiled(*args):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            counts = compiler.instruction_counts(folder)
            assert counts
            return outputs

        with patch.object(kernel, 'simulate_batch', side_effect=compiled) as launch:
            result = kernel.simulate(data)
        assert launch.call_count == batches
        return result

    return run


def _fields(state):
    yield 'time', state.time
    for level in ('dof', 'joint'):
        for name, value in getattr(state, level)._asdict().items():
            yield f'{level}_{name}', value


def _trace(execute, starts, frames):
    from neuron_sim.sensors.observation.joint_load_envelope import kernel as envelope
    model = None
    state = reference = None
    worst = 0.
    for load, positive, negative, dt, options in frames:
        load = np.asarray(load, np.float32)
        if model is None:
            model = Model(Option(), {'nv': load.shape[1]}, {'jnt_dofadr': np.asarray(starts, np.int32)}, {}, np.float32)
        args = load, np.asarray(positive, np.float32), np.asarray(negative, np.float32), starts, dt
        data = envelope.bind(*args, state=state, **options)
        previous = reference
        reference = joint_load_envelope(*args, valid=options.get('valid', True), reset_ids=options.get('reset_ids', ()),
                                        state=previous)
        frozen = ~data.selected
        if frozen.any():
            for (_, current), (_, old) in zip(_fields(reference), _fields(previous), strict=True):
                current[frozen] = old[frozen]
        result = execute(model, data)
        for name, expected in _fields(reference):
            actual = getattr(result, name)
            assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
            if frozen.any():
                old_bits = getattr(state, name)[frozen].view(np.uint32)
                np.testing.assert_array_equal(actual[frozen].view(np.uint32), old_bits)
            if name.endswith(('time', 'duration', 'excess')):
                np.testing.assert_array_equal(actual, expected, err_msg=name)
            np.testing.assert_array_equal(actual[expected == 0].view(np.uint32), 0)
            error = abs(actual.astype(float) - expected)
            ratio = error / ((abs(expected.astype(float)) + 1) * (16 * np.finfo(np.float32).eps))
            assert np.all(ratio <= 1), (name, ratio.max())
            worst = max(worst, ratio.max(initial=0.))
        state = result
    return state


@pytest.mark.simulator
@pytest.mark.compiled
def test_reversal_and_first_peak(execute):
    result = _trace(execute, [0], [([[force]], [2], [8], step, {})
                                   for force, step in [(4, .25), (-16, .5), (-8, .125)]])
    assert result.dof_peak_time.item() == .25
    assert result.joint_duration.item() == 0


@pytest.mark.simulator
@pytest.mark.compiled
def test_handoff_and_independent_maxima(execute):
    limits = [1, 10, 3]
    result = _trace(execute, [0], [([row], limits, limits, .25, {})
                                   for row in ([3, 15, 0], [0, -30, 9], [-3, 0, 0])])
    assert result.joint_duration.item() == .75
    assert result.joint_peak_time.item() == .25


@pytest.mark.simulator
@pytest.mark.compiled
def test_disabled_and_invalid_axes(execute):
    result = _trace(execute, [0, 2], [([[-2, 3, 4, 1]], [0, 1, 1, 1], [1, 0, 1, 1], 1, {}),
                                     ([[20, -30, np.inf, np.nan]], [0, 1, 1, 1], [1, 0, 1, 1], .5,
                                      dict(valid=[True, True, False, False]))])
    np.testing.assert_array_equal(result.joint_duration, 0)
    np.testing.assert_array_equal(result.joint_peak, [[3, 4]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_local_reset_and_frozen_rows(execute):
    initial = np.full((7, 2), 9)
    sample = np.arange(14).reshape(7, 2)
    options = dict(reset_ids=[0, 1, 2, 2], selected=np.arange(7) != 1)
    result = _trace(execute, [0, 1], [(initial, [1, 1], [2, 1], .5, {}),
                                      (sample, [2, 2], [1, 2], .25, options),
                                      (-sample, [3, 1], [2, 4], .125, {})])
    np.testing.assert_array_equal(result.time[:4], [.375, .625, .375, .875])


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail_runtime_inputs(execute):
    rng = np.random.default_rng(176)
    frames = []
    for step in range(3):
        load = rng.uniform(-12, 12, (129, 5)).astype(np.float32)
        valid = rng.random(load.shape) > .18
        load[~valid] = np.nan
        options = dict(valid=valid, reset_ids=np.flatnonzero((np.arange(129) + step) % 13 == 0))
        frames.append((load, [1.2, 3 + step, 0, 4.7, 6], [4, 0, 1.7, 2, 3.5 + step],
                       rng.uniform(.001, .15, 129), options))
    _trace(execute, [0, 1, 4], frames)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_no_axes(execute):
    _trace(execute, [], [(np.empty((7, 0)), [], [], .5, {})])
