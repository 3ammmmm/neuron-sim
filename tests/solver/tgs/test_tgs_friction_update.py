"""Exercise the resident friction solve and the committed, not trial, delta.

The compiled cases compare actual trn2 compiler simulation outputs on successive frames.
The reference cases are independent linear-solve and geometric checks for a TGS friction update.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.tgs.tgs_friction_update.reference import tgs_friction_update
from neuron_sim.solver.tgs.tgs_friction_update.reference import tgs_friction_update as reference
from tests.support.fixtures import assert_fields

closed_cases = pytest.mark.parametrize('matrix,speed,radius,expected,active', [
    pytest.param([[2, 1], [1, 3]], [0, 5], 10, [4, 2], True, id='coupled'),
    pytest.param([[2, -1], [-1, 3]], [0, 5], 10, [2, 2], True, id='negative-cross'),
    pytest.param(np.eye(2), [-3, -4], 5, [3, 4], True, id='sliding'),
    pytest.param(np.eye(2), [3, 4], 5, [0, 0], True, id='cancel'),
    pytest.param(np.eye(2), [0, 0], 2.5, [1.5, 2], True, id='lower-load'),
    pytest.param(np.eye(2), [np.nan, np.inf], 0, [0, 0], True, id='release'),
    pytest.param(np.zeros((2, 2)), [1, 2], 0, [3, 4], False, id='fixed'),
    pytest.param([[1, -2], [-2, 4]], [1, 2], 1, [3, 4], False, id='singular'),
    pytest.param(-np.eye(2), [1, 2], 5, [3, 4], False, id='negative-definite'),
])


def _closed_form(kernel, launch, matrix, speed, radius, expected, active):
    args = tuple(np.array([[value]], 'f') for value in (speed, matrix, [3, 4], radius, 1)) + (np.ones((1, 1), bool),)
    data = SimpleNamespace(nenv=1, **dict(zip(kernel.reads, args, strict=True)))
    accumulated, delta, mask = launch(*next(kernel.batches(data)))
    actual = accumulated[:1, 0], delta[:1, 0], mask[:1, 0, :, 0]
    target = np.array([[expected]], 'f')
    _compare(actual, (target, target - args[2], np.array([[active]])), 'closed')
    _compare(actual, reference(*args), 'reference')


@pytest.mark.simulator
@closed_cases
def test_kernel_closed_form(matrix, speed, radius, expected, active):
    from neuron_sim.solver.tgs.tgs_friction_update import kernel as update

    kernel = update.build()
    _closed_form(kernel, kernel.simulate_batch, matrix, speed, radius, expected, active)


def _frame(nenv, second, feedback=None):
    rng = np.random.default_rng(114 + second)
    shape = (nenv, 9)
    velocity = rng.uniform(-3, 3, (*shape, 2)).astype('f')
    matrix = np.empty((*shape, 2, 2), 'f')
    matrix[..., 0, 0] = rng.uniform(1, 4, shape)
    matrix[..., 1, 1] = rng.uniform(1, 4, shape)
    matrix[..., 0, 1] = matrix[..., 1, 0] = rng.uniform(-.7, .7, shape)
    normal = rng.uniform(.5, 4, shape).astype('f')
    friction = rng.uniform(.1, 1, shape).astype('f')
    valid = np.ones(shape, bool)
    old = rng.uniform(-2, 2, (*shape, 2)).astype('f') if feedback is None else feedback
    if not second:
        old[:, :2] = [3, 4]
        old[:, 7] = np.nan
        old[-1:, 2, 0] = np.nan
    matrix[:, 0] = [[2, 1], [1, 3]]
    velocity[:, 0] = [0, 0] if second else [0, 5]
    velocity[:, 1] = 0
    normal[:, :2] = [10, 2.5 if second else 5]
    friction[:, :2] = 1
    matrix[:, 2] = [[1, 2], [2, 4]]
    matrix[:, 3] = -np.eye(2) if second else [[1, 2], [2, 1]]
    normal[:, 4] = 0
    friction[:, 5] = 0
    velocity[:, 2:6] = [np.nan, np.inf]
    valid[:, 6 if second else 7] = False
    matrix[~valid] = np.inf
    velocity[~valid] = np.nan
    normal[~valid] = np.inf
    friction[~valid] = np.nan
    return velocity, matrix, old, normal, friction, valid


def _compare(actual, expected, label):
    np.testing.assert_array_equal(actual[2], expected[2])
    for field, got, want in zip(('accumulated', 'delta'), actual[:2], expected[:2], strict=True):
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        np.testing.assert_array_equal(got[~expected[2]], want[~expected[2]])
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        ratio = np.zeros_like(want, dtype=np.float64)
        ratio[finite] = abs(got[finite].astype('d') - want[finite]) / (abs(want[finite].astype('d')) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[index] <= 16 * np.finfo(np.float32).eps, (field, index, got[index], want[index])


def _sequence(kernel, launch, nenv):
    def run(label, args, poison=False):
        data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, args, strict=True)))
        batches = []
        for batch, inputs in enumerate(kernel.batches(data)):
            count = min(128, nenv - 128 * batch)
            if poison:
                for array in inputs[:-1]:
                    array[count:] = np.nan
                inputs[-1][count:] = 0
            outputs = launch(*inputs)
            assert len(outputs) == 3
            for output, width in zip(outputs, (2, 2, 1), strict=True):
                assert output.shape == (128, 1, 9, width)
                if poison:
                    np.testing.assert_array_equal(output[count:], 0)
            assert outputs[2].dtype == np.int32
            batches.append(outputs)
        accumulated, delta, active = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
        actual = accumulated, delta, active[..., 0]
        _compare(actual, reference(*args), label)
        return actual

    first = run('first', _frame(nenv, False))
    args = _frame(nenv, True, first[0])
    second = run('feedback', args)
    padded = run('padding', args, poison=True)
    for original, changed in zip(second, padded, strict=True):
        np.testing.assert_array_equal(original.view(np.uint32), changed.view(np.uint32))
    args[0][-1, 0] = [0, -5]
    tail = run('tail', args)
    for original, changed in zip(second[:2], tail[:2], strict=True):
        different = original.view(np.uint32) != changed.view(np.uint32)
        np.testing.assert_array_equal(np.argwhere(np.any(different, axis=-1)), [[nenv - 1, 0]])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_feedback(nenv):
    from neuron_sim.solver.tgs.tgs_friction_update import kernel as update

    kernel = update.build(nslot=9)
    _sequence(kernel, kernel.simulate_batch, nenv)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,slots', [(0, 2), (1, 0), (7, 3), (129, 5)])
def test_host_ports(nenv, slots):
    from neuron_sim.solver.tgs.tgs_friction_update import kernel as update

    args = tuple(array[:, :slots] for array in _frame(nenv, False))
    actual = update.tgs_friction_update(*args)
    assert actual[2].dtype == bool
    for got, want in zip(actual, reference(*args), strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_inline_lifetime(group):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs.tgs_friction_update import kernel as update

    cx = _conv.Context(group)
    inputs = [cx.temp(9, width) for width in (2, 4, 2, 1, 1)]
    inputs.append(cx.temp(9, 1, np.int32))
    outputs = update.emit(cx, *inputs)
    assert cx.instructions['DMA'] == 0
    for tile in (*inputs, *outputs):
        cx.release(tile)
    assert cx.live == 0
    assert cx.peak == update.build(G=group, nslot=9).sbuf_peak <= _conv.CAPACITY


@pytest.fixture
def compiler(tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled

    folders = count()

    def launch(kernel, *inputs):
        folder = tmp_path / str(next(folders))
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        return outputs

    return launch


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_feedback(compiler, nenv):
    from neuron_sim.solver.tgs.tgs_friction_update import kernel as update

    kernel = update.build(nslot=9)
    _sequence(kernel, lambda *args: compiler(kernel, *args), nenv)


@pytest.mark.compiled
@closed_cases
def test_compiled_closed_form(compiler, matrix, speed, radius, expected, active):
    from neuron_sim.solver.tgs.tgs_friction_update import kernel as update

    kernel = update.build()
    _closed_form(kernel, lambda *args: compiler(kernel, *args), matrix, speed, radius, expected, active)


def _update(velocity, response, old, normal, friction, valid):
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        new, delta, active = tgs_friction_update(velocity, response, old, normal, friction, valid)
    assert new.shape == delta.shape == old.shape
    assert new.dtype == delta.dtype == old.dtype
    assert active.shape == valid.shape and active.dtype == np.bool_
    return new, delta, active


def _reference_compare(actual, expected):
    assert_fields({"efc_frictionloss": actual}, {"efc_frictionloss": expected},
                  "constraint_contact_elliptic", dtype=actual.dtype)


def _compare_delta(delta, change, old, expected):
    if delta.dtype == np.float64:
        _reference_compare(delta, change)
        return
    scale = np.maximum(np.abs(old), np.abs(expected)) + 1
    bound = 16 * np.finfo(np.float32).eps * scale
    ratio = np.abs(delta - change) / bound
    assert np.max(ratio, initial=0) <= 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "matrix, speed, normal, mu, valid, expected, active",
    [
        pytest.param([[2, 1], [1, 3]], [0, 5], 10, 1, True, [4, 2], True, id="coupled"),
        pytest.param(np.eye(2), [-3, -4], 10, 0.5, True, [3, 4], True, id="radial"),
        pytest.param(np.eye(2), [0, 0], 5, 1, True, [3, 4], True, id="boundary"),
        pytest.param(np.eye(2), [3, 4], 5, 1, True, [0, 0], True, id="cancel"),
        pytest.param(np.eye(2), [0, 0], 5, 0.5, True, [1.5, 2], True, id="lower-load"),
        pytest.param(np.eye(2), [2, 3], 0, 1, True, [0, 0], True, id="no-load"),
        pytest.param(np.eye(2), [2, 3], 5, 0, True, [0, 0], True, id="no-friction"),
        pytest.param(np.zeros((2, 2)), [1, 2], 5, 1, True, [3, 4], False, id="static"),
        pytest.param([[1, 2], [2, 4]], [1, 2], 5, 1, True, [3, 4], False, id="singular"),
        pytest.param([[1, 2], [2, 1]], [1, 2], 5, 1, True, [3, 4], False, id="indefinite"),
        pytest.param(-np.eye(2), [1, 2], 5, 1, True, [3, 4], False, id="negative"),
        pytest.param(np.eye(2), [1, 2], 5, 1, False, [0, 0], False, id="disabled"),
    ],
)
def test_reference_closed_form(dtype, matrix, speed, normal, mu, valid, expected, active):
    args = [np.array([[value]], dtype=dtype) for value in (speed, matrix, [3, 4], normal, mu)]
    new, delta, mask = _update(*args, np.array([[valid]]))
    np.testing.assert_array_equal(mask, [[active]])
    np.testing.assert_array_equal(new, [[expected]])
    np.testing.assert_array_equal(delta, np.array([[expected]]) - ([3, 4] if valid else 0))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv, slots", [(1, 0), (1, 6), (7, 6), (129, 6)])
def test_batch(dtype, nenv, slots):
    env, slot = np.indices((nenv, slots))
    valid = (env + slot) % 6 != 5
    response = np.empty((*valid.shape, 2, 2), dtype=dtype)
    response[..., 0, 0] = 2 + env % 3
    response[..., 1, 1] = 3 + slot
    response[..., 0, 1] = response[..., 1, 0] = (-1.0) ** (env + slot)
    response[slot == 1] = [[1, -1], [-1, 1]]
    velocity = np.stack((2 + env / 32, -3 - slot / 4), axis=-1).astype(dtype)
    old = np.stack((-1 - slot / 8, 1 + env / 64), axis=-1).astype(dtype)
    normal = (slot * (1 + env % 4)).astype(dtype)
    friction = ((env + slot) % 5 / 4).astype(dtype)
    for array in (response, velocity, old, normal):
        array[~valid] = np.inf
    friction[~valid] = 0
    expected = np.zeros_like(old, dtype=np.float64)
    change = np.zeros_like(expected)
    participating = valid & (slot != 1)
    for index in zip(*np.nonzero(valid), strict=True):
        previous = old[index].astype(np.float64)
        if not participating[index]:
            expected[index] = previous
            continue
        trial = previous - np.linalg.solve(response[index].astype(np.float64), velocity[index].astype(np.float64))
        radius = float(normal[index]) * friction[index].item()
        length = np.linalg.norm(trial)
        expected[index] = trial if length <= radius else radius * (trial / length)
        change[index] = expected[index] - previous
    new, delta, active = _update(velocity, response, old, normal, friction, valid)
    np.testing.assert_array_equal(active, participating)
    _reference_compare(new, expected)
    np.testing.assert_array_equal(new[~participating], expected[~participating])
    np.testing.assert_array_equal(delta[~participating], change[~participating])
    _compare_delta(delta[participating], change[participating], old[participating], expected[participating])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rotated_basis(dtype):
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]], dtype=dtype)
    matrix = np.array([[[[3, -1], [-1, 2]]]], dtype=dtype)
    velocity = np.array([[[5, -5]]], dtype=dtype)
    old = np.array([[[2, 1]]], dtype=dtype)
    unit = np.ones((1, 1), dtype=dtype)
    new, delta, active = _update(velocity @ rotation.T, rotation @ matrix @ rotation.T, old @ rotation.T,
                                 unit * 2, unit, unit.astype(bool))
    expected = 2 * np.array([1, 3]) / np.sqrt(10)
    rotated = (expected @ rotation.T)[None, None]
    _reference_compare(new, rotated)
    _compare_delta(delta, ((expected - [2, 1]) @ rotation.T)[None, None], old @ rotation.T, rotated)
    np.testing.assert_array_equal(active, [[True]])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_two_rounds(dtype):
    matrix = np.array([[[[2, 1], [1, 3]]]], dtype=dtype)
    velocity = np.array([[[0, 5]]], dtype=dtype)
    old = np.array([[[3, 4]]], dtype=dtype)
    unit = np.ones((1, 1), dtype=dtype)
    for expected, change in [([4, 2], [1, -2]), ([4, 2], [0, 0])]:
        old, delta, active = _update(velocity, matrix, old, unit * 5, unit, unit.astype(bool))
        np.testing.assert_array_equal(old, [[expected]])
        np.testing.assert_array_equal(delta, [[change]])
        np.testing.assert_array_equal(active, [[True]])
        velocity += (matrix @ delta[..., None])[..., 0]
        np.testing.assert_array_equal(velocity, 0)
