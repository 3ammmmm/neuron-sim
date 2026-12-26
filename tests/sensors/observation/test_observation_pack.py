"""Byte-exact checks of observation routing, including the padded physical ports."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sensors.observation.observation_pack import reference as numpy_ref
from neuron_sim.sensors.observation.observation_pack.reference import Route, observation_pack, observation_unpack
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _kernel_same(actual, expected):
    assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
    np.testing.assert_array_equal(actual.flatten().view(np.uint8), expected.flatten().view(np.uint8))


def _fields(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        _kernel_same(actual[name], expected[name])


def _physical(reverse, args, result):
    state, addresses, third, fourth = args
    data = state.copy() if reverse else fourth.copy()
    metadata = np.zeros_like(data, dtype=np.float32 if reverse else np.uint32)
    for row, column in np.ndindex(addresses.shape):
        component = int(addresses[row, column])
        if reverse:
            if fourth[row, column]:
                data[row, component] = third[row, column]
                metadata[row, component] += 1
        elif third[row, component]:
            data[row, column] = state[row, component]
            metadata[row, column] = 1
    _kernel_same(result[0], data)
    _kernel_same(result[1], metadata)


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path):
    calls = []
    if request.param == 'trn2':
        compiler = compiled_support.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def observe(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    def run(kernel, *args):
        assert tuple(port.shape for port in args) == kernel.shapes
        assert tuple(port.dtype for port in args) == kernel.input_dtypes
        before = tuple(port.copy() for port in args)
        calls.append(kernel)
        if request.param == 'nki':
            result = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            with patch.object(compiler, '_compile_bir_to_neff', observe):
                neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
            stats = resources(folder)
            assert neff and stats['neff_bytes'] > 0
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= 212984
        for port, original in zip(args, before, strict=True):
            _kernel_same(port, original)
        _physical(kernel.segment == 'observation_unpack', args, result)
        return result

    run.calls = calls
    return run


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv,width', [(1, 5), (7, 9), (127, 6), (128, 12), (129, 8), (257, 7)])
def test_reuse(launch, nenv, width):
    from neuron_sim.sensors.observation.observation_pack import kernel as device
    rng = np.random.default_rng(170 + width)
    source = rng.standard_normal((nenv, 10), dtype=np.float32)
    source[0, :5] = [-0., np.nan, np.inf, -np.inf, -17.5]
    for step, fill in enumerate((-17.5, np.nan)):
        order = np.roll(np.arange(nenv), step)
        fields = {'time': source[order, 0], 'qpos': source[order, 1:4][:, ::-1],
                  'xpos': source[order, 4:].reshape(nenv, 2, 3).transpose(0, 2, 1),
                  'empty': np.empty((nenv, 0), np.float32)}
        original = {name: array.copy() for name, array in fields.items()}
        columns = rng.permutation(width)
        routes = [('time', 0, columns[0]), ('missing', 5, columns[1]), ('time', 0, columns[2])]
        for row in order:
            choices = [('xpos', index) for index in range(6)] + [('qpos', index) for index in range(3)]
            rng.shuffle(choices)
            pairs = zip(choices, columns[3:-1], strict=False)
            routes.extend(numpy_ref.Route(*choice, column, row) for choice, column in pairs)
        masks = {'xpos': rng.random(fields['xpos'].shape) > 0.3}
        options = dict(available=masks, fill_value=fill)
        expected, bits = numpy_ref.observation_pack(fields, routes, width, **options)
        frame, valid = device.observation_pack(fields, reversed(routes), width, launch=launch, **options)
        _kernel_same(frame, expected)
        _kernel_same(valid, bits)
        _fields(fields, original)
        valid[(np.arange(nenv) + step) % 2 == 0, columns[0]] = False
        valid[(np.arange(nenv) + step) % 2 == 1, columns[2]] = False
        frame[:, columns[2]] = 987
        frame[~valid] = -999
        targets = {name: rng.standard_normal(array.shape, dtype=np.float32) for name, array in fields.items()}
        before = {name: array.copy() for name, array in targets.items()}
        want = numpy_ref.observation_unpack(targets, routes, frame, valid)
        restored = device.observation_unpack(targets, routes, frame, valid, launch=launch)
        _fields(restored, want)
        _fields(targets, before)
        assert all(not np.shares_memory(targets[name], restored[name]) for name in targets)
    batches = (nenv + 127) // 128
    assert len(launch.calls) == 4 * batches
    pack, unpack = launch.calls[0], launch.calls[batches]
    for actual, expected in zip(launch.calls, ([pack] * batches + [unpack] * batches) * 2, strict=True):
        assert actual is expected


@pytest.mark.simulator
@pytest.mark.compiled
def test_padding_isolation(launch):
    from neuron_sim.sensors.observation.observation_pack import kernel as device
    fields = {'time': np.arange(7, dtype=np.float32)}
    routes = [('time', 0, 1), ('time', 0, 0)]

    def poison(kernel, *args):
        for port in args:
            np.testing.assert_array_equal(port[7:], np.broadcast_to(port[0], port[7:].shape))
        args[0][7:] = np.nan
        if kernel.segment == 'observation_unpack':
            args[3][7:] = 1
        return launch(kernel, *args)

    frame, valid = device.observation_pack(fields, routes, 3, fill_value=-8, launch=poison)
    expected, bits = numpy_ref.observation_pack(fields, routes, 3, fill_value=-8)
    _kernel_same(frame, expected)
    _kernel_same(valid, bits)
    valid[:, 1] = False
    frame[:, 0] += 13
    actual = device.observation_unpack(fields, routes, frame, valid, launch=poison)
    _fields(actual, numpy_ref.observation_unpack(fields, routes, frame, valid))
    assert len(launch.calls) == 2


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fill', [-0., -7., np.nan])
def test_exact_round_trip(launch, fill):
    from neuron_sim.sensors.observation.observation_pack import kernel as device
    fields = {'signal': np.array([[fill, -0., np.nan, np.inf, -np.inf], [1, 2, 3, 4, 5]], np.float32)}
    routes = [('signal', index, 5 - index) for index in range(5)]
    result = device.observation_pack(fields, routes, 6, fill_value=fill, launch=launch)
    expected = numpy_ref.observation_pack(fields, routes, 6, fill_value=fill)
    for actual, want in zip(result, expected, strict=True):
        _kernel_same(actual, want)
    targets = {'signal': np.broadcast_to(np.float32(44), (2, 5))}
    _fields(device.observation_unpack(targets, routes, *result, launch=launch), fields)
    assert len(launch.calls) == 2


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('routes', [[], [('absent', 0, 1)], [('time', 0, 1, 0)], [('time', 0, 1)]])
def test_illegal_last_row(launch, routes):
    from neuron_sim.sensors.observation.observation_pack import kernel as device
    fields = {'time': np.arange(129, dtype=np.float32)}
    before = fields['time'].copy()
    routes = [('time', 0, 0), *routes]
    frame = np.full((129, 2), 77, np.float32)
    valid = np.ones(frame.shape, bool)
    valid[:-1, 1] = False
    for module, options in [(numpy_ref, {}), (device, {'launch': launch})]:
        with pytest.raises(ValueError):
            module.observation_unpack(fields, routes, frame, valid, **options)
        _kernel_same(fields['time'], before)
    assert len(launch.calls) == 2


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('bad,error', [
    (('qpos', 0, 0, 1), ValueError), (('missing', 1, 0), ValueError), (('qpos', True, 1), ValueError),
    (('qpos', 2, 1), IndexError), (('qpos', -1, 1), IndexError), (('qpos', 1, 2), IndexError),
    (('qpos', 0, 1, 2), IndexError), (('qpos', 1, 1, -1), IndexError), (('missing', -1, 1), IndexError),
    (('empty', 0, 1), IndexError), (('qpos', np.uint64(2**63), 1), IndexError),
])
def test_bad_routes(launch, bad, error):
    from neuron_sim.sensors.observation.observation_pack import kernel as device
    fields = {'qpos': np.arange(4, dtype=np.float32).reshape(2, 2), 'empty': np.empty((2, 0), np.float32)}
    before = {name: array.copy() for name, array in fields.items()}
    routes = [('qpos', 0, 0), bad]
    for module, options in [(numpy_ref, {}), (device, {'launch': launch})]:
        with pytest.raises(error):
            module.observation_pack(fields, routes, 2, **options)
        with pytest.raises(error):
            module.observation_unpack(fields, routes, np.ones((2, 2), np.float32), np.zeros((2, 2), bool), **options)
        _fields(fields, before)
    assert not launch.calls


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv,width', [(0, 4), (7, 0), (7, 4)])
def test_kernel_empty_selection(launch, nenv, width):
    from neuron_sim.sensors.observation.observation_pack import kernel as device
    fields = {'time': np.arange(nenv, dtype=np.float32)}
    result = device.observation_pack(fields, [], width, fill_value=5, launch=launch)
    for actual, expected in zip(result, numpy_ref.observation_pack(fields, [], width, fill_value=5), strict=True):
        _kernel_same(actual, expected)
    _fields(device.observation_unpack(fields, [], *result, launch=launch), fields)
    assert len(launch.calls) == (2 if nenv and width else 0)


def _reference_same(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _check_fields(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        _reference_same(actual[name], expected[name])


def _reference(fields, masks, routes, width, fill, targets):
    nenv = len(fields["time"])
    frame = np.full((nenv, width), fill, dtype=fields["time"].dtype)
    valid = np.zeros((nenv, width), bool)
    restored = {name: array.copy() for name, array in targets.items()}
    for env in range(nenv):
        readings = {}
        for name, array in fields.items():
            for component, value in enumerate(array[env].flat):
                if name not in masks or masks[name][env].flat[component]:
                    readings[name, component] = value
        for name, component, column, row in routes:
            if row not in (env, None) or (name, component) not in readings:
                continue
            value = readings[name, component]
            frame[env, column] = value
            valid[env, column] = True
            restored[name].reshape(nenv, -1)[env, component] = value
    return frame, valid, restored


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("seed", [13, 101])
def test_permuted_routes(dtype, nenv, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(nenv)
    fields = {
        "time": rng.normal(size=nenv).astype(dtype)[order],
        "qpos": rng.normal(size=(nenv, 5)).astype(dtype)[order, ::-1],
        "xpos": rng.normal(size=(nenv, 3, 2)).astype(dtype)[order].transpose(0, 2, 1),
        "qvel": rng.normal(size=(nenv, 2)).astype(dtype)[order],
    }
    masks = {name: rng.random(fields[name].shape) > 0.3 for name in ("xpos", "time")}
    targets = {name: np.full(array.shape, -99, dtype) for name, array in fields.items()}
    original = {name: array.copy() for name, array in fields.items()}
    width = 12
    columns = rng.permutation(width)
    routes = [Route("time", 0, columns[0]), Route("absent", 1, columns[1])]
    choices = [("xpos", component) for component in range(6)] + [("qpos", component) for component in range(5)]
    for env in order:
        for column, index in zip(columns[2:10], rng.permutation(len(choices))[:8], strict=True):
            routes.append(Route(*choices[index], column, env))
    rng.shuffle(routes)
    expected, bits, restored = _reference(fields, masks, routes, width, -3.5, targets)
    frame, valid = observation_pack(fields, routes, width, available=masks, fill_value=-3.5)
    _reference_same(frame, expected)
    _reference_same(valid, bits)
    result = observation_unpack(targets, reversed(routes), frame, valid)
    _check_fields(result, restored)
    _check_fields(fields, original)
    for name, array in targets.items():
        assert np.all(array == -99)
        assert not np.shares_memory(result[name], array)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_complete_round_trip(dtype):
    fields = {"qpos": np.array([[-0., np.nan], [np.inf, -np.inf]], dtype), "time": np.array([3, 4], dtype)}
    routes = [("qpos", 0, 2), ("time", 0, 1), ("qpos", 1, 0)]
    frame, valid = observation_pack(fields, routes, 3, fill_value=np.nan)
    assert valid.all()
    targets = {name: np.broadcast_to(dtype(0), array.shape) for name, array in fields.items()}
    _check_fields(observation_unpack(targets, routes, frame, valid), fields)


@pytest.mark.parametrize("width", [0, 4])
@pytest.mark.parametrize("nenv", [0, 7])
def test_reference_empty_selection(width, nenv):
    fields = {"qpos": np.empty((nenv, 0)), "time": np.arange(nenv, dtype=float)}
    frame, valid = observation_pack(fields, [], width, fill_value=8)
    _reference_same(frame, np.full((nenv, width), 8.0))
    _reference_same(valid, np.zeros((nenv, width), bool))
    _check_fields(observation_unpack(fields, [], frame, valid), fields)


@pytest.mark.parametrize("fill", [0., -7., np.nan])
def test_real_fill_and_missing(fill):
    fields = {"qpos": np.array([[fill], [22.]])}
    routes = [("qpos", 0, 1), ("sensordata", 0, 0)]
    frame, valid = observation_pack(fields, routes, 3, available={"qpos": np.array([[True], [False]])}, fill_value=fill)
    _reference_same(frame, np.full((2, 3), fill))
    _reference_same(valid, np.array([[False, True, False], [False, False, False]]))
    frame[~valid] = 1234
    targets = {"qpos": np.array([[4.], [5.]]), "sensordata": np.full((2, 1), 42.)}
    result = observation_unpack(targets, routes, frame, valid)
    _reference_same(result["qpos"], np.array([[fill], [5.]]))
    _reference_same(result["sensordata"], targets["sensordata"])


@pytest.mark.parametrize("different", [False, True])
def test_multiple_views(different):
    fields = {"qvel": np.array([[1., 2.], [3., 4.]])}
    routes = [("qvel", 1, 0), ("qvel", 0, 1), ("qvel", 1, 2)]
    frame, valid = observation_pack(fields, routes, 3)
    _reference_same(frame, np.array([[2., 1., 2.], [4., 3., 4.]]))
    assert valid.all()
    frame[:, 2] += different
    targets = {"qvel": np.zeros((2, 2))}
    valid[0, 0] = False
    with pytest.raises(ValueError, match="overlapping writes"):
        observation_unpack(targets, routes, frame, valid)
    assert not targets["qvel"].any()
    valid[1, 2] = False
    result = observation_unpack(targets, routes, frame, valid)
    _reference_same(result["qvel"], np.array([[1., 2. + different], [3., 4.]]))


@pytest.mark.parametrize(("bad", "error"), [
    (("qpos", -1, 1), IndexError), (("qpos", 2, 1), IndexError), (("qpos", np.uint64(2**63), 1), IndexError),
    (("qpos", 1, -1), IndexError), (("qpos", 1, 2), IndexError), (("qpos", 1, 1, -1), IndexError),
    (("qpos", 1, 1, 2), IndexError), (("qpos", True, 1), ValueError), (("qpos", 1., 1), ValueError),
    (("qpos", 1, np.bool_(False)), ValueError), (("qpos", 1, 1, False), ValueError),
    (("qpos", 1, 0, 1), ValueError), (("missing", 0, 0), ValueError), (("missing", -1, 1), IndexError),
    (("empty", 0, 1), IndexError), ((None, 0, 1), ValueError),
])
def test_bad_address_atomic(bad, error):
    fields = {"qpos": np.arange(4.).reshape(2, 2), "empty": np.zeros((2, 0))}
    original = {name: array.copy() for name, array in fields.items()}
    routes = [("qpos", 0, 0), bad]
    frame = np.full((2, 2), 99.)
    valid = np.array([[True, False], [True, False]])
    with pytest.raises(error):
        observation_pack(fields, routes, 2)
    _check_fields(fields, original)
    with pytest.raises(error):
        observation_unpack(fields, routes, frame, valid)
    _check_fields(fields, original)
    assert np.all(frame == 99.)
    _reference_same(valid, np.array([[True, False], [True, False]]))


@pytest.mark.parametrize("routes", [[], [("absent", 0, 0)], [("time", 0, 0, 0)]])
def test_valid_without_target(routes):
    fields = {"time": np.arange(2.)}
    with pytest.raises(ValueError):
        observation_unpack(fields, routes, np.full((2, 1), 77.), np.ones((2, 1), bool))
    _reference_same(fields["time"], np.arange(2.))


@pytest.mark.parametrize("mask", [np.ones(2, bool), np.ones((2, 1)), np.ones((1, 1), bool)])
def test_bad_availability(mask):
    with pytest.raises(ValueError):
        observation_pack({"qpos": np.ones((2, 1))}, [], 0, available={"qpos": mask})


@pytest.mark.parametrize("array", [np.ones(3), np.ones(2, np.float32), np.ones(2, int), np.array(1.)])
def test_inconsistent_batch(array):
    with pytest.raises(ValueError):
        observation_pack({"time": np.zeros(2), "qpos": array}, [], 0)


@pytest.mark.parametrize(("frame", "valid"), [
    (np.ones(2), np.ones(2, bool)), (np.ones((2, 1), np.float32), np.ones((2, 1), bool)),
    (np.ones((3, 1)), np.ones((3, 1), bool)), (np.ones((2, 1)), np.ones((2, 1))),
    (np.ones((2, 1)), np.ones((2, 2), bool)),
])
def test_bad_frame(frame, valid):
    with pytest.raises(ValueError):
        observation_unpack({"time": np.zeros(2)}, [("time", 0, 0)], frame, valid)
