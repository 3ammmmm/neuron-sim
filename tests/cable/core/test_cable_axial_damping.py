"""Closed-form endpoint forces and work rates for cable dampers, then the float32 kernel against the reference.

The kernel cases cover closed forms, dissipation and independent physical batches.
The compiled cases replay the scheduled damper against independent reference frames.
"""

import json
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_damping.reference import run
from neuron_sim.cable.core.cable_axial_damping.reference import run as reference
from tests.support.chip_probe import resources
from tests.support.mujoco_reference import metrics


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


@pytest.mark.parametrize('relative, damping, rate, force, power', [
    pytest.param([0, 0, 0], 2, 0, [0, 0, 0], 0, id='translation'),
    pytest.param([3, 4, 0], 2, 5, [6, 8, 0], -50, id='stretch'),
    pytest.param([-3, -4, 0], 3, -5, [-9, -12, 0], -75, id='compression'),
    pytest.param([0, 0, 7], 2, 0, [0, 0, 0], 0, id='transverse'),
    pytest.param([3, 4, 7], 2, 5, [6, 8, 0], -50, id='mixed'),
    pytest.param([3, 4, 0], 0, 5, [0, 0, 0], 0, id='zero-damping'),
])
def test_reference_hand_edge(dtype, relative, damping, rate, force, power):
    start = np.array([[2, -1, 4]], dtype=dtype)
    end = np.array([[5, 3, 4]], dtype=dtype)
    left = np.array([[1, 2, -3]], dtype=dtype)
    right = left + np.array(relative, dtype=dtype)
    result = run(start, end, left, right, damping, True)
    expected = np.array([force], dtype=dtype)
    np.testing.assert_array_equal(result.force_start, expected, strict=True)
    np.testing.assert_array_equal(result.force_end, -expected, strict=True)
    np.testing.assert_array_equal(result.extension_rate, np.array([rate], dtype=dtype), strict=True)
    np.testing.assert_array_equal(result.edge_valid, np.array([True]), strict=True)
    assert np.sum(left * result.force_start + right * result.force_end) == power

    swapped = run(end, start, right, left, damping, True)
    np.testing.assert_array_equal(swapped.force_start, -expected, strict=True)
    np.testing.assert_array_equal(swapped.force_end, expected, strict=True)
    np.testing.assert_array_equal(swapped.extension_rate, result.extension_rate, strict=True)


def test_reference_adjacent_edges(dtype, nenv):
    position = np.zeros((nenv, 5, 3), dtype=dtype)
    position[:, :, 2] = [1, 3, 6, 6, 8]
    velocity = np.zeros_like(position)
    velocity[:, :, 2] = [1, 3, 2, 9, 13]
    velocity[-1, 0, 2] = 6
    valid = np.tile([True, True, True, False], (nenv, 1))
    valid[-1, 3] = nenv > 1
    with np.errstate(all='raise'):
        result = run(position[:, :-1], position[:, 1:], velocity[:, :-1], velocity[:, 1:],
                     [2, 5, 7, 3], valid)
    expected = np.zeros((nenv, 4, 3), dtype=dtype)
    expected[:, :, 2] = [4, -5, 0, 0]
    expected[-1, 0, 2] = -6
    rates = np.tile(np.array([2, -1, 0, 0], dtype=dtype), (nenv, 1))
    rates[-1, 0] = -3
    flags = np.tile([True, True, False, False], (nenv, 1))
    if nenv > 1:
        expected[-1, 3, 2] = 12
        rates[-1, 3] = 4
        flags[-1, 3] = True
    np.testing.assert_array_equal(result.force_start, expected, strict=True)
    np.testing.assert_array_equal(result.force_end, -expected, strict=True)
    np.testing.assert_array_equal(result.extension_rate, rates, strict=True)
    np.testing.assert_array_equal(result.edge_valid, flags, strict=True)


def test_reference_spatial_dissipation(dtype, nenv):
    rng = np.random.default_rng(3003)
    axis = rng.standard_normal((nenv, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    left = rng.standard_normal((nenv, 3))
    rate = rng.uniform(-2, 2, (nenv, 1))
    right = left + rate * axis + np.cross(axis, left)
    end = (3 * axis).astype(dtype)
    left, right = left.astype(dtype), right.astype(dtype)
    result = run(np.zeros_like(end), end, left, right, 0.5, True)
    rule = json.loads((metrics.assets_dir() / 'tolerances.json').read_text())['segments']['passive']['*']['qfrc_damper']
    expected = 0.5 * rate * axis
    error = np.abs(result.force_start - expected) / (np.abs(expected) + rule['floor'])
    assert error.max() <= rule[np.dtype(dtype).name]
    np.testing.assert_array_equal(result.force_start + result.force_end, np.zeros_like(end), strict=True)
    power = np.sum(left * result.force_start + right * result.force_end, axis=-1)
    assert np.all(power <= 0)


@pytest.mark.parametrize('damping', [-1, np.inf, np.nan])
def test_reference_invalid_damping(dtype, damping):
    start = np.zeros((1, 3), dtype=dtype)
    with pytest.raises(ValueError, match='damping'):
        run(start, start + 1, start, start, damping, True)


RULES = json.loads((metrics.assets_dir() / 'tolerances.json').read_text())['segments']
FORCE = RULES['passive']['*']['qfrc_damper']
RATE = RULES['velocity']['*']['ten_velocity']


def simulate(inputs):
    from neuron_sim.cable.core.cable_axial_damping import kernel as cable
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        return cable.run(*inputs)


def exact(inputs, force, rate, flags):
    result = simulate(inputs)
    for got, want, numpy_ref in zip(result, (force, -force, rate, flags), reference(*inputs), strict=True):
        np.testing.assert_array_equal(got, want, strict=True)
        np.testing.assert_array_equal(got, numpy_ref, strict=True)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('relative, damping, rate, force, power', [
    pytest.param([0, 0, 0], 2, 0, [0, 0, 0], 0, id='translation'),
    pytest.param([3, 4, 0], 2, 5, [6, 8, 0], -50, id='stretch'),
    pytest.param([-3, -4, 0], 3, -5, [-9, -12, 0], -75, id='compression'),
    pytest.param([0, 0, 7], 2, 0, [0, 0, 0], 0, id='transverse'),
    pytest.param([3, 4, 7], 2, 5, [6, 8, 0], -50, id='mixed'),
    pytest.param([3, 4, 0], 0, 5, [0, 0, 0], 0, id='zero-damping'),
])
def test_kernel_hand_edge(nenv, relative, damping, rate, force, power):
    start = np.tile(np.array([2, -1, 4], np.float32), (nenv, 1))
    end = start + np.array([3, 4, 0], np.float32)
    left = np.tile(np.array([1, 2, -3], np.float32), (nenv, 1))
    right = left + np.array(relative, np.float32)
    expected = np.tile(np.array(force, np.float32), (nenv, 1))
    rates = np.full(nenv, rate, np.float32)
    flags = np.ones(nenv, bool)
    result = exact((start, end, left, right, damping, True), expected, rates, flags)
    np.testing.assert_array_equal(np.sum(left * result.force_start + right * result.force_end, axis=-1), power)
    exact((end, start, right, left, damping, True), -expected, rates, flags)


@pytest.mark.simulator
def test_kernel_adjacent_edges(nenv, monkeypatch):
    import nki

    launches = []
    original = nki.simulate

    def record(kernel):
        launches.append(kernel)
        return original(kernel)

    monkeypatch.setattr(nki, 'simulate', record)
    position = np.zeros((nenv, 5, 3), np.float32)
    position[:, :, 2] = [1, 3, 6, 6, 8]
    velocity = np.zeros_like(position)
    velocity[:, :, 2] = [1, 3, 2, 9, 13]
    velocity[-1, 0, 2] = 6
    valid = np.tile([True, True, True, False], (nenv, 1))
    valid[-1, 3] = nenv > 1
    expected = np.zeros((nenv, 4, 3), np.float32)
    expected[:, :, 2] = [4, -5, 0, 0]
    expected[-1, 0, 2] = -6
    rates = np.tile(np.array([2, -1, 0, 0], np.float32), (nenv, 1))
    rates[-1, 0] = -3
    flags = np.tile([True, True, False, False], (nenv, 1))
    if nenv > 1:
        expected[-1, 3, 2] = 12
        rates[-1, 3] = 4
        flags[-1, 3] = True
    with np.errstate(all='raise'):
        exact((position[:, :-1], position[:, 1:], velocity[:, :-1], velocity[:, 1:], [2, 5, 7, 3], valid),
              expected, rates, flags)
    assert len(launches) == (nenv + 127) // 128
    assert all(kernel is launches[0] for kernel in launches)


def spatial(nenv):
    rng = np.random.default_rng(3003)
    axis = rng.standard_normal((nenv, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    left = rng.standard_normal((nenv, 3))
    rate = rng.uniform(-2, 2, (nenv, 1))
    right = left + rate * axis + np.cross(axis, left)
    end = (3 * axis).astype(np.float32)
    return np.zeros_like(end), end, left.astype(np.float32), right.astype(np.float32), 0.5, True


def check(result, inputs):
    numpy_ref = reference(*inputs)
    np.testing.assert_array_equal(result.edge_valid, numpy_ref.edge_valid, strict=True)
    np.testing.assert_array_equal(result.force_end, -result.force_start, strict=True)
    for name, rule in zip(numpy_ref._fields[:3], (FORCE, FORCE, RATE), strict=True):
        got, want = getattr(result, name), getattr(numpy_ref, name)
        assert got.shape == want.shape and got.dtype == np.float32
        finite = np.isfinite(want)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        np.testing.assert_array_equal(got[want == 0], 0)
        error = np.zeros(want.shape, np.float64)
        expected = want[finite].astype(np.float64)
        error[finite] = np.abs(got[finite] - expected) / (np.abs(expected) + rule['floor'])
        index = np.unravel_index(error.argmax(), error.shape)
        assert error[index] <= rule['kernel'], (name, index, error[index])


@pytest.mark.simulator
def test_kernel_spatial_dissipation(nenv):
    inputs = spatial(nenv)
    baseline = simulate(inputs)
    check(baseline, inputs)
    assert np.all(np.sum((inputs[2] - inputs[3]) * baseline.force_start, axis=-1) <= 0)
    inputs[3][-1] += inputs[1][-1]
    changed = simulate(inputs)
    check(changed, inputs)
    assert np.all(np.sum((inputs[2] - inputs[3]) * changed.force_start, axis=-1) <= 0)
    for before, after in zip(baseline, changed, strict=True):
        np.testing.assert_array_equal(before[:-1], after[:-1], strict=True)
    assert changed.extension_rate[-1] > baseline.extension_rate[-1]


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [np.inf, np.nan])
def test_nonfinite_and_broadcast(bad):
    end = np.array([[[[np.nan, np.inf, 0], [0, 0, 0]], [[0, 0, 2], [1, -1, 1]]]], np.float32)
    velocity = np.array([[[[np.inf, 0, 0], [np.nan, 0, 0]], [[0, 0, 3], [bad, 0, 0]]]], np.float32)
    start = np.zeros_like(end)
    inputs = (start, end, start, velocity, [[2], [3]], [[False, True], [True, True]])
    result = simulate(inputs)
    check(result, inputs)
    np.testing.assert_array_equal(result.force_start[:, 0], 0)
    np.testing.assert_array_equal(result.force_start[0, 1, 0], [0, 0, 9])


@pytest.mark.simulator
@pytest.mark.parametrize('damping', [-1, np.inf, np.nan])
def test_kernel_invalid_damping(damping):
    from neuron_sim.cable.core.cable_axial_damping import kernel as cable

    start = np.zeros((1, 3), np.float32)
    with pytest.raises(ValueError, match='damping'):
        cable.run(start, start + 1, start, start, damping, True)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.cable.core.cable_axial_damping import kernel as cable
    from tests.support import compiled

    inputs = spatial(128)
    kernel = cable.build()
    values = (*inputs[:4], np.full(128, inputs[4], np.float32), np.ones(128, np.int32))
    physical = tuple(value.reshape(shape) for value, shape in zip(values, kernel.shapes, strict=True))
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, outputs = compile_trn2(kernel.function, *physical, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    left, right, rate, valid = outputs
    np.testing.assert_array_equal(valid, np.ones(kernel.shapes[-1], np.int32), strict=True)
    check(cable.AxialDamping(left[:, 0, 0], right[:, 0, 0], rate[:, 0, 0, 0], valid[:, 0, 0, 0].astype(bool)), inputs)


READS = ('start', 'end', 'velocity_start', 'velocity_end', 'damping', 'valid')
WRITES = ('force_start', 'force_end', 'extension_rate', 'edge_valid')
VECTOR = (128, 1, 4, 3)
SCALAR = (128, 1, 4, 1)
OUTPUTS = (VECTOR, VECTOR, SCALAR, SCALAR)
OUTPUT_DTYPES = (np.float32,) * 3 + (np.int32,)
LIMIT = 16 * np.finfo(np.float32).eps


def _frame(nenv, change=None):
    env = np.arange(nenv, dtype=np.float32)
    nodes = np.tile(np.array([[0, 0, 0], [1, 1, 2], [3, -2, 3], [2, 2, 5], [5, 4, 3]], np.float32), (nenv, 1, 1))
    speed = np.tile(np.array([[1, -2, 1], [2, -1, 3], [-1, 1, 2], [2, 3, 4], [3, 2, 1]], np.float32), (nenv, 1, 1))
    speed[:, 2, 0] -= env / 128
    damping = (1 + env[:, None] / 256) * np.array([.5, 2, 3, 1.25], np.float32)
    valid = np.ones_like(damping, bool)
    if change == 'axial':
        speed[:, 0] += [2, 2, 4]
    elif change == 'transverse':
        speed[:, 0] += [4, -4, 0]
    elif change == 'pure_transverse':
        speed[:, 0] = speed[:, 1] + [3, -3, 0]
    elif change == 'damping':
        damping[:, 1] *= .25
        damping[:, 3] *= 2
    elif change == 'zero_damping':
        damping[:, 2] = 0
    elif change == 'rotate':
        nodes[:, 2] = [0, 3, -1]
    elif change == 'collapse':
        nodes[:, 2] = nodes[:, 1]
    elif change == 'disable':
        valid[::2, 1] = False
    elif change == 'nonfinite':
        valid[:, 3] = False
        nodes[:, 4] = [np.nan, np.inf, -np.inf]
        speed[-1, 0, 0] = np.nan
    start, end = nodes[:, :-1].copy(), nodes[:, 1:].copy()
    left, right = speed[:, :-1].copy(), speed[:, 1:].copy()
    if change == 'reverse':
        for first, second in ((start, end), (left, right)):
            first[-1, 3], second[-1, 3] = second[-1, 3].copy(), first[-1, 3].copy()
    return start, end, left, right, damping, valid


def _batches(kernel, inputs):
    nenv = len(inputs[0])
    data = SimpleNamespace(nenv=nenv, **dict(zip(READS, inputs, strict=True)))
    for offset, args in zip(range(0, nenv, 128), kernel.batches(data), strict=True):
        rows = np.arange(offset, offset + 128)
        rows[rows >= nenv] = 0
        for arg, source, shape, dtype in zip(args, inputs, kernel.shapes, kernel.dtypes, strict=True):
            np.testing.assert_array_equal(arg, source[rows].astype(dtype).reshape(shape), strict=True)
        yield args, min(128, nenv - offset)


def _unpack(tiles, count):
    fields = []
    for tile, shape, dtype in zip(tiles, OUTPUTS, OUTPUT_DTYPES, strict=True):
        assert tile.shape == shape and tile.dtype == dtype
        fields.append(tile[:count, 0] if shape == VECTOR else tile[:count, 0, :, 0])
    return fields


def _check(outputs, inputs, label):
    expected = reference(*inputs)
    np.testing.assert_array_equal(outputs[3], expected.edge_valid.astype(np.int32), strict=True)
    for name, value, target in zip(WRITES[:3], outputs[:3], expected[:3], strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        inactive = ~expected.edge_valid | (expected.extension_rate == 0)
        if name != 'extension_rate':
            inactive |= inputs[4] == 0
        np.testing.assert_array_equal(value[inactive], target[inactive], strict=True)
        error = np.zeros(target.shape, np.float64)
        ref = target[finite].astype(np.float64)
        error[finite] = np.abs(value[finite] - ref) / (1 + np.abs(ref))
        env, edge, *_ = np.unravel_index(error.argmax(), error.shape)
        report = f'{label} {name} max_scaled={error.max():.9g} env={env} edge={edge} ratio={error.max()/LIMIT:.9g}'
        assert error.max() <= LIMIT, report


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.cable.core.cable_axial_damping import kernel as cable
    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    kernel = cable.build(4)
    assert (kernel.segment, kernel.reads, kernel.writes, kernel.G) == ('cable_axial_damping', READS, WRITES, 1)
    assert (kernel.input_names, kernel.output_names) == (None, None)
    assert kernel.shapes == (VECTOR,) * 4 + (SCALAR,) * 2
    assert kernel.dtypes == (np.float32,) * 5 + (np.int32,)
    assert Path(kernel.compile()['neff']).stat().st_size > 0
    folder = tmp_path_factory.mktemp('cable_axial_damping')
    initial = _frame(128)
    (args, _), = _batches(kernel, initial)
    compile_neff = compiled._compile_bir_to_neff

    def observe(*params):
        artifact = compile_neff(*params)
        assert artifact.target == 'trn2' and Path(artifact.neff_path) == folder / 'kernel.neff'
        assert tuple(spec.name for spec in artifact.input_specs) == READS
        for specs, shapes, dtypes in ((artifact.input_specs, kernel.shapes, kernel.dtypes),
                                      (artifact.output_specs, OUTPUTS, OUTPUT_DTYPES)):
            for spec, shape, dtype in zip(specs, shapes, dtypes, strict=True):
                assert tuple(spec.shape) == shape and str(spec.dtype) == np.dtype(dtype).name
        return artifact

    with patch.object(compiled, '_compile_bir_to_neff', side_effect=observe) as build, \
            _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    build.assert_called_once()
    stats = resources(folder)
    assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    _check(_unpack(first, 128), initial, 'compile')
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    command = [root / 'starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
               '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
    files = [work / f'value_output_{index}-birsim.npy' for index in range(4)]

    def run(inputs, label):
        batches = []
        for ports, count in _batches(kernel, inputs):
            for name, port in zip(READS, ports, strict=True):
                np.save(work / f'{name}.npy', port)
            for path in files:
                path.unlink()
            launch = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=30)
            assert (launch.stdout + launch.stderr).count('bir_sim_0 finished') == 1
            batches.append(_unpack(map(np.load, files), count))
        outputs = tuple(np.concatenate(parts) for parts in zip(*batches, strict=True))
        _check(outputs, inputs, f'{label} nenv={len(inputs[0])} launches={len(batches)}')

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('change', ['axial', 'transverse', 'pure_transverse', 'damping', 'zero_damping',
                                    'rotate', 'collapse', 'disable', 'reverse', 'nonfinite'])
def test_compiled_frames(compiled, change, nenv):
    for label, mutation in (('A', None), ('B', change), ('A2', None)):
        compiled(_frame(nenv, mutation), f'{change} {label}')
