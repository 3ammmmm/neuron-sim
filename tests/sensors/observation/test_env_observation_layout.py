"""Run the same observation and inverse checks on both NKI execution levels."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime.layout import field_shapes, table
from neuron_sim.sensors.observation.env_observation_layout.reference import env_observation_layout
from neuron_sim.sensors.observation.env_observation_layout.reference import env_observation_layout as reference
from neuron_sim.sensors.observation.observation_history.reference import observation_history
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_field_slices_and_inverse(dtype, nenv):
    model = SimpleNamespace(nu=4, nout=3)
    specs = table(model)
    sources = {}
    for number, name in enumerate(("ctrl", "actuator_force", "time")):
        tail, _ = field_shapes(specs[name], model)
        values = np.empty((nenv, *tail), dtype=dtype)
        values.flat[:] = 1000 * number + np.arange(values.size)
        sources[name] = values
    fields = {"force": ("actuator_force", 0, 3), "clock": ("time", 0, 1),
              "end": ("ctrl", 2, 2), "first": ("ctrl", 0, 1)}
    groups = {"policy": ["end", "force", "end"], "debug": ["clock", "first"], "empty": []}
    ids = np.arange(nenv - 1, -1, -2)
    active = np.arange(nenv) % 5 != 2
    force_valid = (np.arange(nenv)[:, None] + np.arange(3)) % 3 != 1
    masks = {"actuator_force": force_valid, "ctrl": [True, True, False, True]}
    sources["actuator_force"][~force_valid] = np.nan
    sources["ctrl"][:, 2] = np.inf
    before = {name: array.copy() for name, array in sources.items()}
    result = env_observation_layout(sources, fields, groups, env_ids=ids, env_valid=active,
                                    channel_valid=masks, fill_value=-31.25)
    assert result.spans == {"force": ("actuator_force", 0, 3, 0), "clock": ("time", 0, 1, 3),
                            "end": ("ctrl", 2, 2, 4), "first": ("ctrl", 0, 1, 6)}
    assert_array_equal(result.env_ids, ids)
    expected = np.full((len(ids), 7), -31.25, dtype=dtype)
    bits = np.zeros(expected.shape, bool)
    for row, env in enumerate(ids):
        if active[env]:
            bits[row] = [*force_valid[env], True, False, True, True]
            raw = np.array([*before["actuator_force"][env], before["time"][env],
                            *before["ctrl"][env, 2:], before["ctrl"][env, 0]], dtype=dtype)
            expected[row, bits[row]] = raw[bits[row]]
    assert_array_equal(result.flat, expected, strict=True)
    assert_array_equal(result.valid, bits, strict=True)
    columns = {"policy": [4, 5, 0, 1, 2, 4, 5], "debug": [3, 6], "empty": []}
    assert result.groups.keys() == columns.keys()
    for name, order in columns.items():
        view = result.groups[name]
        assert_array_equal(view.columns, order)
        assert_array_equal(view.values, expected[:, order], strict=True)
        assert_array_equal(view.valid, bits[:, order], strict=True)
        assert all(not array.flags.writeable for array in view)

    base = {name: np.full_like(array, -88) for name, array in before.items()}
    rebuilt = {name: array.copy() for name, array in base.items()}
    edited = expected + dtype(17)
    edited[~bits] = np.nan
    for row, env in enumerate(ids):
        if active[env]:
            for channel in range(3):
                if force_valid[env, channel]:
                    rebuilt["actuator_force"][env, channel] = edited[row, channel]
            rebuilt["time"][env] = edited[row, 3]
            rebuilt["ctrl"][env, [3, 0]] = edited[row, 5:7]
    restored = result.restore(base, edited)
    roundtrip = result.restore(sources)
    for name in before:
        assert_array_equal(restored[name], rebuilt[name], strict=True)
        assert_array_equal(roundtrip[name], before[name], strict=True)
        assert_array_equal(sources[name], before[name], strict=True)
        assert_array_equal(base[name], -88)


def test_history_fragments(dtype):
    obs = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=dtype)
    zeros = np.zeros(3, int)
    first = observation_history(obs, np.zeros((3, 2, 3), dtype), zeros, zeros, [0])
    history = observation_history(obs + 10, first.ring, first.cursor, first.length, [1, 0, 2],
                                  reset_ids=[1, 2], active=[True, True, False], fill_value=999)
    result = env_observation_layout(
        {"history": history.view}, {"latest": ("history", 3, 3), "past": ("history", 1, 2), "old": ("history", 6, 1)},
        {"pair": ["past", "latest"]}, channel_valid={"history": history.valid[..., None]}, fill_value=-2,
    )
    expected = np.array([[11, 12, 13, 2, 3, -2], [14, 15, 16, -2, -2, -2], [-2] * 6], dtype=dtype)
    assert_array_equal(result.flat, expected, strict=True)
    assert_array_equal(result.valid, expected != -2)
    assert_array_equal(result.groups["pair"].values, expected[:, [3, 4, 0, 1, 2]])
    base = np.full_like(history.view, -77)
    restored = result.restore({"history": base})["history"]
    expected_history = base.copy()
    expected_history[0, 0, 1:] = [2, 3]
    expected_history[:2, 1] = [[11, 12, 13], [14, 15, 16]]
    assert_array_equal(restored, expected_history, strict=True)


def test_strided_full_permutation(dtype):
    values = np.arange(129 * 12, dtype=dtype).reshape(129, 3, 4)[:, ::-1, ::2]
    ids = (np.arange(129) * 17 + 128) % 129
    result = env_observation_layout({"xpos": values}, {"mid": ("xpos", 1, 4)}, {}, env_ids=ids)
    expected = np.stack([values[env].flatten()[1:5] for env in ids])
    assert_array_equal(result.flat, expected, strict=True)
    assert result.valid.all()
    result.flat[0, 2] = -5
    restored = result.restore({"xpos": values})["xpos"]
    changed = values.copy()
    changed[128, 1, 1] = -5
    assert_array_equal(restored, changed, strict=True)


@pytest.mark.parametrize("nenv,width,ids", [(0, 3, None), (7, 0, None), (7, 3, [])])
def test_empty_axes(dtype, nenv, width, ids):
    sources = {"act": np.zeros((nenv, width), dtype)}
    result = env_observation_layout(sources, {"all": ("act", 0, width)}, {"repeat": ["all", "all"]}, env_ids=ids)
    rows = nenv if ids is None else 0
    assert result.flat.shape == result.valid.shape == (rows, width)
    assert result.groups["repeat"].values.shape == (rows, width * 2)
    assert_array_equal(result.restore(sources)["act"], sources["act"], strict=True)


def test_fill_is_not_a_validity_marker(dtype):
    source = np.array([[-0., 0., np.nan, np.inf]], dtype=dtype)
    result = env_observation_layout({"qpos": source}, {"state": ("qpos", 0, 4)}, {"pair": ["state", "state"]},
                                    channel_valid={"qpos": [True, False, True, True]})
    assert_array_equal(result.valid, [[True, False, True, True]])
    assert np.signbit(result.flat[0, 0])
    assert_array_equal(result.restore({"qpos": np.ones_like(source)})["qpos"], [[0, 1, np.nan, np.inf]])
    with pytest.raises(ValueError):
        result.groups["pair"].values[0, 4] = 7


@pytest.mark.parametrize("start,width", [(-1, 1), (2, 2), (3, -1), (1.5, 1), (1, 1)])
def test_reject_out_of_bounds_and_overlap(start, width):
    fields = {"primary": ("qvel", 0, 2), "other": ("qvel", start, width)}
    with pytest.raises(ValueError):
        env_observation_layout({"qvel": np.ones((2, 3))}, fields, {})


@pytest.mark.parametrize("options", [
    {"env_ids": [1, 1]}, {"env_ids": [-1]}, {"env_ids": [2]}, {"env_ids": [0.5]},
    {"env_valid": [True]}, {"env_valid": [1, 0]}, {"channel_valid": {"qpos": [True, False]}},
    {"channel_valid": {"qpos": [0, 1, 1]}}, {"channel_valid": {"typo": False}},
])
def test_reject_ambiguous_rows_and_masks(options):
    with pytest.raises(ValueError):
        env_observation_layout({"qpos": np.ones((2, 3))}, {"all": ("qpos", 0, 3)}, {}, **options)


@pytest.fixture(params=['nki', 'trn2'])
def launches(request, monkeypatch, tmp_path):
    from neuron_sim.sensors.observation.env_observation_layout import kernel as device
    calls = []
    simulate = device._conv.Kernel.simulate_batch
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled_support.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def with_stats(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
            assert compiled.target == 'trn2'
            return compiled

        monkeypatch.setattr(compiler, '_compile_bir_to_neff', with_stats)

    def launch(kernel, *args):
        calls.append(kernel.segment)
        assert 0 < kernel.sbuf_peak <= device._conv.CAPACITY
        for value, shape, dtype in zip(args, kernel.shapes, kernel.dtypes, strict=True):
            assert value.shape == shape and value.dtype == dtype
        if request.param == 'nki':
            return simulate(kernel, *args)
        folder = tmp_path / str(len(calls))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        return outputs

    monkeypatch.setattr(device._conv.Kernel, 'simulate_batch', launch)
    return calls


def _check(launches, sources, fields, groups, **options):
    from neuron_sim.sensors.observation.env_observation_layout import kernel as device
    start = len(launches)
    before = {name: array.copy() for name, array in sources.items()}
    expected = reference(sources, fields, groups, **options)
    result = device.env_observation_layout(sources, fields, groups, **options)
    assert result.spans == expected.spans and result.shapes == expected.shapes
    assert_array_equal(result.env_ids, expected.env_ids, strict=True)
    assert_array_equal(result.flat, expected.flat, strict=True)
    assert_array_equal(result.valid, expected.valid, strict=True)
    assert not result.valid.flags.writeable and not result.env_ids.flags.writeable
    assert result.groups.keys() == expected.groups.keys()
    base = {name: -1000 - np.arange(array.size, dtype=np.float32).reshape(array.shape)
            for name, array in sources.items()}
    saved = {name: array.copy() for name, array in base.items()}
    edited = np.arange(result.flat.size, dtype=np.float32).reshape(result.flat.shape) + 301
    edited[~expected.valid] = np.nan
    if options.get('env_ids') is None:
        result.flat[:] = edited
        actual = result.restore(base)
    else:
        actual = result.restore(base, edited)
    wanted = expected.restore(saved, edited)
    for name, view in result.groups.items():
        for array, target in zip(view, expected.groups[name], strict=True):
            assert not array.flags.writeable
            assert_array_equal(array, target, strict=True)
    for name in sources:
        assert_array_equal(actual[name], wanted[name], strict=True)
        assert_array_equal(sources[name], before[name], strict=True)
        assert_array_equal(base[name], saved[name], strict=True)
        assert not np.shares_memory(actual[name], base[name])
    pack_batches = (len(result.env_ids) + 127) // 128
    restore_batches = (len(next(iter(sources.values()))) + 127) // 128
    assert launches[start:] == [device.BINDING.segment] * pack_batches + [device.RESTORE.segment] * restore_batches


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_adjacent_fields(launches, nenv):
    rows = np.arange(nenv)
    sources = {'ctrl': np.arange(nenv * 5, dtype=np.float32).reshape(nenv, 5),
               'force': np.arange(nenv * 3, dtype=np.float32).reshape(nenv, 3) + 5000,
               'time': np.arange(nenv, dtype=np.float32) + 7000}
    fields = {'end': ('ctrl', 3, 2), 'force': ('force', 0, 3), 'clock': ('time', 0, 1),
              'zero': ('ctrl', 2, 0), 'first': ('ctrl', 0, 1)}
    groups = {'actor': ['clock', 'first', 'end', 'end'], 'empty': [], 'critic': ['force', 'zero', 'clock']}
    ids = (rows * 17 + nenv - 1) % nenv
    _check(launches, sources, fields, groups, env_ids=ids, env_valid=rows % 5 != 2,
           channel_valid={'force': (rows[:, None] + np.arange(3)) % 4 != 1}, fill_value=-17.25)


@pytest.mark.simulator
@pytest.mark.compiled
def test_strided_subset(launches):
    from neuron_sim.sensors.observation.env_observation_layout import kernel as device
    data = np.arange(11 * 12, dtype=np.float32).reshape(11, 3, 4)[:, ::-1, ::2]
    _check(launches, {'pos': data}, {'mid': ('pos', 1, 4)}, {'empty': []}, env_ids=[10, 3, 0, 5])
    empty = device.run({'pos': data}, {'mid': ('pos', 1, 4)}, {'repeat': ['mid', 'mid']}, env_ids=[])
    view = empty.groups['repeat']
    assert view.values.shape == view.valid.shape == (0, 8)
    assert_array_equal(view.columns, list(range(4)) * 2)
    assert_array_equal(empty.restore({'pos': data})['pos'], data, strict=True)
    assert len(launches) == 2


@pytest.mark.simulator
@pytest.mark.compiled
def test_missing(launches):
    values = np.array([[np.nan, 8, np.inf, -np.inf, 0], [1, 2, 3, 4, 5]], np.float32)
    _check(launches, {'state': values}, {'all': ('state', 0, 5)}, {'twice': ['all', 'all']},
           env_valid=[True, False], channel_valid={'state': [False, True, True, False, True]}, fill_value=8)


@pytest.mark.simulator
@pytest.mark.compiled
def test_roundtrip(launches):
    from neuron_sim.sensors.observation.env_observation_layout import kernel as device
    values = np.array([[-0., 2, np.nan], [3, 4, 5], [6, 7, 8]], np.float32)
    sources = {'state': values, 'unused': np.empty((3, 0), np.float32)}
    fields = {'right': ('state', 2, 1), 'left': ('state', 0, 1)}
    expected = reference(sources, fields, {})
    result = device.run(sources, fields, {})
    assert result.spans == expected.spans and result.groups == {}
    assert_array_equal(result.valid, expected.valid, strict=True)
    assert_array_equal(result.flat, expected.flat, strict=True)
    assert np.signbit(result.flat[0, 1])
    restored = result.restore(sources)
    for name, original in sources.items():
        assert_array_equal(restored[name], original, strict=True)
    assert np.signbit(restored['state'][0, 0])
    assert launches == [device.BINDING.segment, device.RESTORE.segment]


@pytest.mark.simulator
@pytest.mark.compiled
def test_history_frames(launches):
    values = np.arange(9, dtype=np.float32).reshape(3, 3)
    zeros = np.zeros(3, int)
    first = observation_history(values, np.zeros((3, 2, 3), np.float32), zeros, zeros, [1, 0, 2])
    second = observation_history(values + 20, first.ring, first.cursor, first.length, [1, 0, 2],
                                 reset_ids=[1], active=[True, True, False])
    for frame in (first, second):
        _check(launches, {'history': frame.view}, {'new': ('history', 3, 3), 'old': ('history', 1, 2),
                                                   'expired': ('history', 6, 1)}, {'pair': ['old', 'new']},
               channel_valid={'history': frame.valid[..., None]}, fill_value=-8)


@pytest.mark.simulator
@pytest.mark.compiled
def test_runtime_descriptors(launches):
    data = np.arange(35, dtype=np.float32).reshape(5, 7)
    for start, width, order in [(0, 1, ['right', 'left']), (1, 3, ['left', 'right'])]:
        fields = {'left': ('data', start, width), 'right': ('data', 4, 4 - width)}
        _check(launches, {'data': data}, fields, {'both': order}, env_ids=[4, start, 3])
