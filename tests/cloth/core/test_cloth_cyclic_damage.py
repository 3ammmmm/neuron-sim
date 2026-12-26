"""Scalar turning points and closed-form membrane forces on two UV charts.

Run the same trajectories in NKI and trn2 instruction simulation.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_cyclic_damage.reference import cloth_cyclic_damage
from neuron_sim.cloth.core.cloth_cyclic_damage.reference import CyclicHistory
from neuron_sim.cloth.core.cloth_cyclic_damage.reference import cloth_cyclic_damage as numpy_ref
from tests.support import compiled as compiled_support

FACE = np.array([[0, 1, 2]])
UV = np.array([[0, 0], [1, 0], [0, 1]])
BASE = (4, 2, 3)
RATE = (0.5, 1, 0.25)
FLOOR = (0.25, 0, 0.5)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _sample(dtype, stretch, transverse, skew, history=None, **kwargs):
    current = np.array([[[0, 0, 0], [stretch, 0, 0], [skew, transverse, 0]]], dtype=dtype)
    return cloth_cyclic_damage(UV.astype(dtype), current, FACE, *BASE, RATE, history, residual=FLOOR, **kwargs)


def _scalar(samples, rate):
    extrema = [0.0]
    last = 0.0
    direction = 0
    for value in samples:
        if value == last:
            continue
        sign = 1 if value > last else -1
        if direction and direction != sign:
            extrema.append(last)
        direction, last = sign, value
    loss = sum(rate * (end - start)**2 for start, end in zip(extrema[:-1], extrema[1:], strict=True))
    return last, direction, extrema[-1], min(loss, 1.0)


@pytest.mark.parametrize('path', [
    [(1, 1, 0), (1.25, 1, 0), (1.5, 1, 0), (1.25, 1, 0), (1, 1, 0), (0.5, 1, 0), (1.25, 1, 0)],
    [(0.5, 1.5, 0), (0.75, 1.25, 0), (1.25, 0.5, 0), (1, 1, 0), (0.75, 1.25, 0)],
    [(1, 1, 0.5), (1, 1, 0.5), (1, 1, -0.5), (1, 1, 0.25), (1, 1, -0.25)],
    [(2, 2, 1), (0.5, 0.5, -1), (1.5, 1.5, 1), (0.75, 0.75, -1)],
])
def test_triangle_path(dtype, path):
    samples = [[], [], []]
    history = None
    for stretch, transverse, skew in path:
        result = _sample(dtype, stretch, transverse, skew, history)
        history = result.history
        assert result.valid.item()
        strains = ((stretch**2-1)/2, (transverse**2+skew**2-1)/2, stretch*skew)
        for series, value in zip(samples, strains, strict=True):
            series.append(value)
        expected = np.array([_scalar(series, rate) for series, rate in zip(samples, RATE, strict=True)]).T
        for field, row in zip(history, expected, strict=True):
            assert field.dtype == dtype
            np.testing.assert_array_equal(field, row[None, None])
        moduli = BASE * (1 - expected[-1] * (1 - np.array(FLOOR)))
        axial, lateral, shear = moduli * strains
        right = -0.5 * np.array([stretch*axial + skew*shear, transverse*shear, 0])
        top = -0.5 * np.array([stretch*shear + skew*lateral, transverse*lateral, 0])
        forces = np.array([-right-top, right, top])
        np.testing.assert_array_equal(result.strain[0, 0], strains)
        np.testing.assert_array_equal(result.stiffness[0, 0], moduli)
        np.testing.assert_array_equal(result.face_force[0, 0], forces)
        np.testing.assert_array_equal(result.node_force[0], forces)


def test_hold_after_reversal(dtype):
    peak = _sample(dtype, 1.5, 0.5, 0.5)
    state = _sample(dtype, 1.25, 1, -0.25, peak.history)
    assert np.all(state.history.damage > 0)
    frozen = [field.copy() for field in (*state.history, state.stiffness, state.node_force)]
    for _ in range(8):
        state = _sample(dtype, 1.25, 1, -0.25, state.history)
        for field, expected in zip((*state.history, state.stiffness, state.node_force), frozen, strict=True):
            np.testing.assert_array_equal(field, expected)


def test_axis_exchange_and_rotation(dtype):
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    order = [1, 0, 2]
    original = swapped = None
    for stretch, transverse, skew in [(1.5, 0.75, 0.5), (1, 1.25, -0.25), (1.25, 1, 0.125)]:
        result = _sample(dtype, stretch, transverse, skew, original)
        current = np.array([[[0, 0, 0], [stretch, 0, 0], [skew, transverse, 0]]], dtype=dtype)
        moved = cloth_cyclic_damage(UV[:, ::-1].astype(dtype), current @ rotation + 3, FACE,
                                    2, 4, 3, np.array(RATE)[order], swapped, residual=np.array(FLOOR)[order])
        original, swapped = result.history, moved.history
        for before, after in zip((*original, result.strain, result.stiffness),
                                 (*swapped, moved.strain, moved.stiffness), strict=True):
            np.testing.assert_array_equal(after, before[..., order])
        np.testing.assert_array_equal(moved.node_force, result.node_force @ rotation)


def test_reset(dtype):
    peak = _sample(dtype, 1.5, 0.5, 0.5)
    prior = _sample(dtype, 1.25, 1, -0.25, peak.history).history
    snapshot = [field.copy() for field in prior]
    reset = _sample(dtype, 0.75, 1.5, 0, prior, reset=True)
    fresh = _sample(dtype, 0.75, 1.5, 0)
    np.testing.assert_array_equal(reset.history, fresh.history)
    np.testing.assert_array_equal(reset.node_force, fresh.node_force)
    np.testing.assert_array_equal(prior, snapshot)


def test_degeneracy(dtype):
    uv = np.array([UV, [[0, 0], [0, 0], [1, 0]], [[0, 0], [1, 0], [2, np.finfo(dtype).eps]]], dtype=dtype)
    faces = np.tile(FACE, (3, 1))
    points = np.array([[[0, 0, 0], [1.5, 0, 0], [0, 1, 0]]], dtype=dtype)
    prior = cloth_cyclic_damage(uv[[0, 0, 0]], points, faces, *BASE, RATE).history
    loaded = cloth_cyclic_damage(uv, points, faces, *BASE, RATE, prior)
    np.testing.assert_array_equal(loaded.face_force[:, 1:], 0)
    np.testing.assert_array_equal(loaded.node_force, [[[1.875, 0, 0], [-1.875, 0, 0], [0, 0, 0]]])
    result = cloth_cyclic_damage(uv, points*0, faces, *BASE, RATE, prior, reset=[False, False, True])
    np.testing.assert_array_equal(result.valid, [[True, False, False]])
    np.testing.assert_array_equal(result.strain[0, 0], [-0.5, -0.5, 0])
    assert result.history.damage[0, 0, 0] == 0.5 * 0.625**2
    for new, old in zip(result.history, prior, strict=True):
        np.testing.assert_array_equal(new[0, 1], old[0, 1])
        np.testing.assert_array_equal(new[0, 2], 0)
    np.testing.assert_array_equal(result.strain[:, 1:], 0)
    np.testing.assert_array_equal(result.stiffness[:, 1:], 0)
    np.testing.assert_array_equal(result.face_force, 0)
    np.testing.assert_array_equal(result.node_force, 0)


def test_zero_rate_and_residual_limits(dtype):
    peak = _sample(dtype, 1.5, 0.5, 0.5)
    points = np.array([[[0, 0, 0], [1.25, 0, 0], [-0.25, 1, 0]]], dtype=dtype)
    result = cloth_cyclic_damage(UV.astype(dtype), points, FACE, *BASE, [0, 16, 16], peak.history,
                                 residual=[0, 1, 0])
    np.testing.assert_array_equal(result.history.damage, [[[0, 1, 1]]])
    np.testing.assert_array_equal(result.stiffness, [[[4, 2, 0]]])
    np.testing.assert_array_equal(result.node_force[0, 1], [-0.703125, 0, 0])


@pytest.mark.parametrize('rate,residual', [(-1, 0), (np.inf, 0), (1, np.nan), (0, 1.25)])
def test_invalid_material(dtype, rate, residual):
    with pytest.raises(ValueError):
        cloth_cyclic_damage(UV.astype(dtype), np.zeros((1, 3, 3), dtype=dtype), FACE, *BASE, rate, residual=residual)


def _reference_check(actual, reference, scale=None):
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - reference) / bound)
    assert ratio <= 1
    return ratio


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    uv = np.array([[0, 0], [2, 0], [1, 1], [3, 1]], dtype=dtype)
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    base = np.array([[1.2, 0.8, 0.4], [0.7, 1.3, 0.6]], dtype=dtype)
    rng = np.random.default_rng(3701)
    series = [[[[], [], []] for _ in faces] for _ in range(count)]
    history = None
    worst = 0
    for step, scale in enumerate([1.25, 0.75, 1.1, 0.9]):
        points = (np.pad(uv, ((0, 0), (0, 1))) * scale + rng.uniform(-0.08, 0.08, (count, 4, 3))).astype(dtype)
        reset = (step == 2) & (np.arange(count)[:, None] % 3 == np.arange(2))
        result = cloth_cyclic_damage(uv, points, faces, *base.T, RATE, history, residual=FLOOR, reset=reset)
        history = result.history
        expected = np.empty((4, count, 2, 3))
        stiffness = np.empty((count, 2, 3))
        forces = np.empty((count, 2, 3, 3))
        nodes = np.zeros(points.shape)
        magnitude = np.zeros(points.shape)
        for env, positions in enumerate(points.astype(float)):
            for face, indices in enumerate(faces):
                origin, right, top = positions[indices]
                warp = (right - origin) / 2
                weft = top - origin - warp
                strains = ((warp @ warp - 1)/2, (weft @ weft - 1)/2, warp @ weft)
                for mode, value in enumerate(strains):
                    path = series[env][face][mode]
                    if reset[env, face]:
                        path.clear()
                    path.append(value)
                    expected[:, env, face, mode] = _scalar(path, RATE[mode])
                damage = expected[-1, env, face]
                stiffness[env, face] = base[face] * (1 - damage * (1 - np.array(FLOOR)))
                axial, lateral, shear = stiffness[env, face] * strains
                pull = axial * warp + shear * weft
                cross = lateral * weft + shear * warp
                forces[env, face] = [(pull+cross)/2, (cross-pull)/2, -cross]
                nodes[env, indices] += forces[env, face]
                magnitude[env, indices] += abs(forces[env, face])
        assert result.valid.all()
        np.testing.assert_array_equal(history.direction, expected[1])
        for actual, target in zip((*history, result.strain, result.stiffness, result.face_force),
                                  (*expected, expected[0], stiffness, forces), strict=True):
            assert actual.dtype == dtype
            worst = max(worst, _reference_check(actual, target))
        assert result.node_force.dtype == dtype
        worst = max(worst, _reference_check(result.node_force, nodes, magnitude))


TOL = 16 * np.finfo(np.float32).eps


def _kernel_check(actual, expected, faces):
    assert actual.valid.dtype == np.bool_
    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_array_equal(actual.history.direction, expected.history.direction)
    magnitude = np.zeros_like(expected.node_force, dtype=float)
    np.add.at(magnitude, (slice(None), faces), abs(expected.face_force))
    worst = 0
    for name in ('strain', 'previous', 'direction', 'reversal', 'damage', 'stiffness', 'face_force', 'node_force'):
        got, ref = (getattr(result.history if name in CyclicHistory._fields else result, name)
                    for result in (actual, expected))
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        if name in ('strain', 'stiffness', 'face_force'):
            np.testing.assert_array_equal(got[~expected.valid], 0)
        scale = magnitude if name == 'node_force' else abs(ref.astype(float))
        ratio = abs(got.astype(float) - ref) / (TOL * (1 + scale))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
    return worst


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from neuron_sim.cloth.core.cloth_cyclic_damage import kernel
    from neuron_sim.runtime.conv import Kernel
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(*args, **kwargs):
            with simulator_only():
                return kernel.cloth_cyclic_damage(*args, **kwargs)
        yield simulate
        return

    tools = compiled_support.namespace()
    launches = []

    def compiled(program, *args):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert program.sbuf_peak <= 212984
        launches.append(neff)
        return outputs

    with patch.object(Kernel, 'simulate_batch', compiled):
        yield kernel.cloth_cyclic_damage
    assert launches


@pytest.mark.parametrize(('case', 'count', 'path'), [
    ('hold', 1, [1.25, 1.25, 1.5]),
    ('reverse', 1, [1.5, 1.25, 0.75]),
    ('axes', 7, [1.2, 0.9]),
    ('oblique', 7, [1.15, 0.85]),
    ('shared', 7, [1.3, 0.8]),
    ('reset', 7, [1.4, 0.7, 1.1]),
    ('cycles', 7, [1.25, 0.75, 1.1, 0.9, 1.3]),
    ('tail', 129, [1.3, 0.8]),
    ('degenerate', 7, [1.2, 0.]),
    ('saturation', 1, [2., 0.5]),
])
def test_path(launch, case, count, path):
    uv = np.array([[0, 0], [2, 0], [1, 1], [3, 1]], np.float32)
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    if case in ('hold', 'reverse', 'saturation'):
        faces = faces[:1]
    reference = uv[faces] if case in ('axes', 'degenerate') else uv
    if case == 'axes':
        reference[1] = reference[1, :, ::-1]
    if case == 'oblique':
        reference = uv @ np.array([[1.1, 0.3], [-0.25, 1.2]], np.float32)
    if case == 'degenerate':
        reference[0, 1] = reference[0, 0]
    rng = np.random.default_rng(137)
    shape = (count, len(faces), 3)
    seed = None
    if case in ('degenerate', 'tail'):
        seed = CyclicHistory(*(np.full(shape, value, np.float32) for value in (0.4, 1, -0.2, 0.125)))
    actual_history = expected_history = seed
    base = rng.uniform(0.5, 2, shape).astype(np.float32)
    worst = 0
    for step, stretch in enumerate(path):
        positions = np.broadcast_to(np.pad(uv, ((0, 0), (0, 1))), (count, 4, 3)).copy()
        positions[..., 0] *= stretch
        if count > 1:
            positions += rng.uniform(-0.08, 0.08, positions.shape).astype(np.float32)
        if case == 'degenerate' and step:
            positions[:] = 0
        reset = (case in ('reset', 'degenerate') and step == 1) & (
            np.arange(count)[:, None] % 3 == np.arange(len(faces)))
        rate = 8 if case == 'saturation' else rng.uniform(0.1, 0.6, shape).astype(np.float32)
        residual = [0., 0.25, 1.] if case == 'saturation' else [0.05, 0.2, 0.4]
        args = (reference, positions, faces, *np.moveaxis(base + step * 0.125, -1, 0), rate)
        expected = numpy_ref(*args, expected_history, residual=residual, reset=reset)
        actual = launch(*args, actual_history, residual=residual, reset=reset)
        worst = max(worst, _kernel_check(actual, expected, faces))
        actual_history, expected_history = actual.history, expected.history
        if case == 'hold':
            np.testing.assert_array_equal(actual.history.damage, 0)
        if case == 'reverse' and step:
            assert actual.history.reversal[0, 0, 0] == 0.625
        if case == 'saturation' and step:
            assert actual.history.damage[0, 0, 0] == 1 and actual.stiffness[0, 0, 0] == 0


@pytest.mark.simulator
def test_nki_inline():
    from neuron_sim.cloth.core.cloth_cyclic_damage import kernel
    from neuron_sim.runtime.conv import Context

    cx = Context(2)
    inputs = [cx.temp(rows, width) for rows, width in ((2, 6), (4, 3), (2, 10), (2, 12))]
    before = cx.live
    outputs = kernel.emit(cx, *inputs, ((0, 1, 2), (3, 2, 1)))
    assert [tile.shape for tile in outputs] == [(2, 16), (2, 12), (4, 3)]
    for tile in outputs:
        cx.release(tile)
    assert cx.live == before and cx.instructions['DMA'] == 0
    assert not cx.free.intersection(tile.slot for tile in inputs)
