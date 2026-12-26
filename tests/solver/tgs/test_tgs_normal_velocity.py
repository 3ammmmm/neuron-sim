"""Closed forms and reference comparisons of TGS contact speeds on actual NKI launches.

The compiled cases rebind both contact endpoints on one scheduled trn2 program.
The reference cases check TGS contact speeds against scalar projections and rigid velocity fields.
"""

import json
import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity
from neuron_sim.solver.tgs.tgs_normal_velocity.reference import tgs_normal_velocity as reference
from tests.support.chip_probe import resources
from tests.support.mujoco_reference import metrics

_SEGMENTS = json.loads((metrics.assets_dir() / "tolerances.json").read_text())["segments"]
_RULE = _SEGMENTS["constraint_contact_frictionless"]["*"]["efc_vel"]


def _compare(actual, inputs):
    expected = reference(**inputs)
    assert actual.dtype == expected.dtype == np.float32
    assert actual.shape == expected.shape
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    np.testing.assert_array_equal(actual[~inputs["valid"]], 0)
    np.testing.assert_array_equal(actual == 0, expected == 0)
    error = np.zeros(expected.shape, np.float64)
    target = expected[finite].astype(np.float64)
    error[finite] = np.abs(actual[finite] - target) / (np.abs(target) + _RULE["floor"])
    env, slot = np.unravel_index(error.argmax(), error.shape)
    assert error.max() <= _RULE["kernel"], (error.max(), env, slot)


def _kernel_check(inputs, group=1):
    import nki

    from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
    from tests.support import kernel_contract_checks as _testing

    with (
        _testing.simulator_only(),
        patch.object(nki, "simulate", wraps=nki.simulate) as launches,
        np.errstate(invalid="raise", over="raise"),
    ):
        actual = tgs_normal_velocity.tgs_normal_velocity(**inputs, G=group)
    nenv, nslot = inputs["valid"].shape
    assert launches.call_count == (nenv + 128 * group - 1) // (128 * group)
    _compare(actual, inputs)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize("speed0,speed1,spin0,spin1,expected", [
    pytest.param(4, 1, 0, 0, -3, id="closing"),
    pytest.param(-2, 3, 0, 0, 5, id="separating"),
    pytest.param(7, 7, 0, 0, 0, id="common-translation"),
    pytest.param(0, 0, 3, 0, -6, id="spin0"),
    pytest.param(0, 0, 0, -2, 8, id="spin1"),
    pytest.param(1, 3, -2, 1, 2, id="both"),
])
def test_kernel_closed_form(speed0, speed1, spin0, spin1, expected):
    inputs = dict(linear=np.array([[[[speed0, 0, 0], [speed1, 0, 0]]]], np.float32),
                  angular=np.array([[[[0, spin0, 0], [0, spin1, 0]]]], np.float32),
                  arm=np.array([[[[1, 0, 2], [3, 0, -4]]]], np.float32),
                  normal=np.array([[[1, 0, 0]]], np.float32), valid=np.array([[True]]))
    assert _kernel_check(inputs).item() == expected


@pytest.mark.simulator
def test_rigid_velocity_field():
    rng = np.random.default_rng(110)
    centers = rng.integers(-8, 9, (7, 5, 2, 3)).astype(np.float32)
    contact = rng.integers(-8, 9, (7, 5, 1, 3)).astype(np.float32)
    gradient = np.array([[0, 2, 3], [-2, 0, -1], [-3, 1, 0]], np.float32)
    angular = np.broadcast_to(np.array([1, 3, -2], np.float32), centers.shape)
    normal = np.broadcast_to(np.array([6, 2, -3], np.float32) / 7, (7, 5, 3))
    inputs = dict(linear=centers @ gradient.T, angular=angular, arm=contact - centers,
                  normal=normal, valid=np.ones((7, 5), bool))
    np.testing.assert_array_equal(_kernel_check(inputs), 0)
    inputs["linear"][:, :, 1] += [6, 2, -3]
    inputs["valid"][:, 1::2] = False
    np.testing.assert_array_equal(_kernel_check(inputs), 7 * inputs["valid"])


def _mixed(nenv):
    rng = np.random.default_rng(109)
    env, slot = np.indices((nenv, 5))
    valid = (env + slot) % 4 != 2
    normal = rng.standard_normal((*valid.shape, 3), dtype=np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    inputs = {name: rng.standard_normal((*valid.shape, 2, 3), dtype=np.float32)
              for name in ("linear", "angular", "arm")}
    inputs["normal"] = normal
    for field in inputs.values():
        field[~valid] = [np.nan, np.inf, -np.inf]
    return dict(**inputs, valid=valid)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_mixed_and_swap(nenv, group):
    inputs = _mixed(nenv)
    original = _kernel_check(inputs, group)
    swapped = {name: inputs[name][:, :, ::-1] for name in ("linear", "angular", "arm")}
    swapped.update(normal=-inputs["normal"], valid=inputs["valid"])
    np.testing.assert_array_equal(_kernel_check(swapped, group), original)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["angular", "arm"])
@pytest.mark.parametrize("side", [0, 1])
def test_reuse_tail(field, side):
    from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity

    inputs = _mixed(129)
    kernel = tgs_normal_velocity.build(5)
    assert kernel.reads == ("linear", "angular", "arm", "normal", "valid")
    with patch.object(tgs_normal_velocity, "build", return_value=kernel), \
            patch.object(kernel, "simulate_batch", wraps=kernel.simulate_batch) as batches:
        before = _kernel_check(inputs)
        inputs[field][-1, 0, side, 2] += 4
        after = _kernel_check(inputs)
    assert batches.call_count == 4
    np.testing.assert_array_equal(np.argwhere(before != after), [[128, 0]])


@pytest.mark.simulator
def test_nonfinite_locations():
    inputs = _mixed(7)
    inputs["linear"][0, 0, 1, 0] = np.nan
    inputs["linear"][3, 0, 0, 2] = np.inf
    inputs["linear"][5, 0, 1, 1] = -np.inf
    actual = _kernel_check(inputs)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(actual).all(axis=1)), [0, 3, 5])


@pytest.mark.simulator
@pytest.mark.parametrize("shape", [(0, 5), (7, 0)])
def test_empty(shape):
    import nki

    from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity

    inputs = {key: field[:, :shape[1]] for key, field in _mixed(shape[0]).items()}
    with patch.object(nki, "simulate", side_effect=AssertionError("empty launch")):
        actual = tgs_normal_velocity.tgs_normal_velocity(**inputs)
    np.testing.assert_array_equal(actual, reference(**inputs), strict=True)


@pytest.mark.compiled
def test_compiled_batch(tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
    from tests.support import compiled

    compiler = compiled.fresh()
    inputs = _mixed(128)
    kernel = tgs_normal_velocity.build(5)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions["DMA"] == 6
    args, = kernel.batches(SimpleNamespace(nenv=128, **inputs))
    np.testing.assert_array_equal(args[-1].reshape(128, 5), inputs["valid"].astype(np.int32), strict=True)
    neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _compare(result.reshape(128, 5), inputs)


SLOTS = 5
TILE = (128, 1, SLOTS, 1)


def _frame(nenv):
    rng = np.random.default_rng(209 + nenv)
    fields = {name: rng.standard_normal((nenv, SLOTS, 2, 3), dtype=np.float32)
              for name in ('linear', 'angular', 'arm')}
    normal = rng.standard_normal((nenv, SLOTS, 3), dtype=np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return dict(**fields, normal=normal, valid=np.ones((nenv, SLOTS), bool))


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
    from tests.support import compiled

    kernel = tgs_normal_velocity.build(SLOTS, G=1)
    assert kernel.reads == ('linear', 'angular', 'arm', 'normal', 'valid')
    assert kernel.writes == ('velocity',)
    assert kernel.dtypes == (np.float32,) * 4 + (np.int32,)
    assert kernel.shapes == tuple((128, 1, SLOTS, width) for width in (6, 6, 6, 3, 1))
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    kernel.compile()

    compiler = compiled.namespace()
    folder = tmp_path_factory.mktemp('velocity')
    initial = _frame(128)
    args, = kernel.batches(SimpleNamespace(nenv=128, **initial))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    resources(folder)
    assert first.shape == TILE
    _compare(first[:, 0, :, 0], initial)

    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    output = work / 'value_output_0-birsim.npy'
    command = [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
               '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}']

    def execute(label, fields):
        nenv = len(fields['valid'])
        chunks = []
        for batch, ports in enumerate(kernel.batches(SimpleNamespace(nenv=nenv, **fields))):
            indices = batch * 128 + np.arange(128)
            rows = np.count_nonzero(indices < nenv)
            indices[rows:] = 0
            for name, port, shape, dtype in zip(kernel.reads, ports, kernel.shapes, kernel.dtypes, strict=True):
                expected = fields[name][indices].astype(dtype).reshape(shape)
                np.testing.assert_array_equal(port, expected, strict=True)
                np.save(work / f'{name}.npy', port)
            output.unlink()
            subprocess.run(command, cwd=work, check=True)
            result = np.load(output)
            assert result.shape == TILE and result.dtype == np.float32
            chunks.append(result[:rows, 0, :, 0])
        assert len(chunks) == (nenv + 127) // 128
        actual = np.concatenate(chunks)
        _compare(actual, fields)
        return actual

    return execute


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frame_sequence(run, nenv):
    fields = _frame(nenv)
    before = run('full', fields)
    for name, side, slot in [('angular', 0, 1), ('arm', 1, 4)]:
        fields[name][-1, slot, side] += [2, -3, 5]
        after = run(name, fields)
        np.testing.assert_array_equal(np.argwhere(after != before), [[nenv - 1, slot]])
        before = after
    fields['normal'] *= -1
    reversed_speed = run('reverse', fields)
    np.testing.assert_array_equal(reversed_speed, -before)
    fields['valid'][::2, 1::2] = False
    fields['valid'][-1, 4] = False
    masked = run('revoke', fields)
    np.testing.assert_array_equal(masked, np.where(fields['valid'], reversed_speed, 0))


@pytest.mark.compiled
@pytest.mark.parametrize('name', ['linear', 'angular', 'arm'])
def test_exchange_endpoints(run, name):
    fields = _frame(129)
    before = run('original', fields)
    fields[name] = fields[name][:, :, ::-1].copy()
    exchanged = run(f'exchange-{name}', fields)
    assert np.all(np.any(exchanged != before, axis=1))


@pytest.mark.compiled
def test_nonfinite_and_inactive(run):
    fields = _mixed(129)
    fields['linear'][0, 0, 0, 0] = np.nan
    fields['linear'][7, 0, 1, 1] = np.inf
    fields['linear'][128, 0, 0, 2] = -np.inf
    actual = run('nonfinite', fields)
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(actual).all(axis=1)), [0, 7, 128])
    fields['valid'][:] = False
    np.testing.assert_array_equal(run('inactive', fields), 0)


@pytest.mark.compiled
def test_common_motion(run):
    fields = _frame(7)
    for name in ('linear', 'angular', 'arm'):
        fields[name][:, :, 1] = fields[name][:, :, 0]
    np.testing.assert_array_equal(run('common', fields), 0)


def _reference_check(linear, angular, arm, normal, valid, expected):
    with np.errstate(invalid="raise", over="raise"):
        actual = tgs_normal_velocity(linear, angular, arm, normal, valid)
    assert actual.shape == valid.shape
    assert actual.dtype == linear.dtype
    np.testing.assert_array_equal(actual[~valid], 0)
    error = np.abs(actual - expected) / (np.abs(expected) + _RULE["floor"])
    assert np.all(error <= _RULE[actual.dtype.name]), error.max()
    return actual


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "speed0,speed1,spin0,spin1,expected",
    [
        pytest.param(3, -1, 0, 0, -4, id="closing"),
        pytest.param(-1, 2, 0, 0, 3, id="separating"),
        pytest.param(0, 0, 2, 0, -6, id="rotation0"),
        pytest.param(0, 0, 0, 3, -6, id="rotation1"),
        pytest.param(1, 4, -2, 1, 7, id="eccentric"),
        pytest.param(5, 5, 0, 0, 0, id="common_translation"),
    ],
)
def test_reference_closed_form(dtype, speed0, speed1, spin0, spin1, expected):
    linear = np.array([[[[1, speed0, 2], [1, speed1, 2]]]], dtype)
    angular = np.array([[[[0, 0, spin0], [0, 0, spin1]]]], dtype)
    arm = np.array([[[[3, 1, 0], [-2, 4, 0]]]], dtype)
    normal = np.array([[[0, 1, 0]]], dtype)
    actual = tgs_normal_velocity(linear, angular, arm, normal, np.array([[True]]))
    np.testing.assert_array_equal(actual, np.array([[expected]], dtype), strict=True)


def _scalar_speed(linear, angular, arm, normal):
    vx, vy, vz = map(float, linear)
    wx, wy, wz = map(float, angular)
    rx, ry, rz = map(float, arm)
    nx, ny, nz = map(float, normal)
    return (
        vx * nx + vy * ny + vz * nz
        + wx * (ry * nz - rz * ny)
        + wy * (rz * nx - rx * nz)
        + wz * (rx * ny - ry * nx)
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv,nslot", [(1, 6), (7, 6), (129, 6), (7, 0)])
def test_scalar_batch(dtype, nenv, nslot):
    rng = np.random.default_rng(9009)
    env, slot = np.indices((nenv, nslot))
    valid = (env + slot) % 5 != 2
    linear, angular, arm = rng.normal(size=(3, nenv, nslot, 2, 3)).astype(dtype)
    direction = rng.normal(size=(nenv, nslot, 3))
    normal = (direction / np.linalg.norm(direction, axis=-1, keepdims=True)).astype(dtype)
    expected = np.zeros(valid.shape)
    for index in zip(*np.nonzero(valid), strict=True):
        speeds = [
            _scalar_speed(linear[index][side], angular[index][side], arm[index][side], normal[index])
            for side in (0, 1)
        ]
        expected[index] = speeds[1] - speeds[0]
    for values in (linear, angular, arm, normal):
        values[~valid & (slot % 2 == 0)] = [np.inf, np.nan, -np.inf]
        values.flags.writeable = False
    actual = _reference_check(linear, angular, arm, normal, valid, expected)
    swapped = _reference_check(linear[..., ::-1, :], angular[..., ::-1, :], arm[..., ::-1, :], -normal, valid,
                               expected)
    np.testing.assert_array_equal(swapped, actual, strict=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("common", [True, False])
def test_rigid_motion(dtype, common):
    rng = np.random.default_rng(9010)
    center = rng.integers(-8, 9, size=(7, 4, 2, 3)).astype(dtype)
    contact = rng.integers(-8, 9, size=(7, 4, 1, 3)).astype(dtype)
    gradient = np.array([[0, -3, 2], [3, 0, -1], [-2, 1, 0]], dtype)
    angular = np.broadcast_to(np.array([1, 2, 3], dtype), center.shape)
    linear = center @ gradient.T + np.array([4, -2, 3], dtype)
    normal = np.broadcast_to(np.array([2, -3, 6], dtype) / 7, contact[:, :, 0].shape)
    expected = np.zeros(center.shape[:2])
    if not common:
        linear[..., 1, :] += [3, -1, 2]
        expected.fill(3)
    _reference_check(linear, angular, contact - center, normal, np.ones_like(expected, bool), expected)
