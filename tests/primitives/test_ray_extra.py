"""Cylinder and heightfield ray emitters, simulated and as a compiled program, against the NumPy functions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.primitives.ray_extra.reference import ray_cylinder, ray_hfield
from neuron_sim.types import Model, Option
from tests.support import compiled

SIZE = ((1., 1.5, 0.),)


def model(rows, cols, flat=False):
    row, col = np.indices((rows, cols))
    heights = np.full((rows, cols), .5) if flat else (.18 + .65*col/(cols-1) + .08*np.cos(row*1.13 + col*.2))
    return Model(Option(), {'nhfield': 1}, {'hfield_nrow': np.array([rows]), 'hfield_ncol': np.array([cols]),
                 'hfield_adr': np.array([2]),
                 'hfield_size': np.array([[2., 1.5, 1.25, .4]], 'f'),
                 'hfield_data': np.r_[0., 0., heights.ravel()].astype('f')}, {}, np.float32)


def wrapper(terrain, kinds, group=1):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.ray_extra import kernel as _ray_extra
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    pnt, vec = cx.temp(3, 1), cx.temp(3, 1)
    outputs = []
    for kind in kinds:
        tile = (_ray_extra.emit_ray_cylinder(cx, pnt, vec, SIZE) if kind == 'cylinder' else
                _ray_extra.emit_ray_hfield(cx, pnt, vec, _ray_extra.build(terrain)))
        outputs.append(tile.slot)
    assert cx.live == (6 + len(outputs))*4*group
    shapes, ops, outputs = tuple(cx.shapes), tuple(cx.ops), tuple(outputs)
    cx.instructions['DMA'] += 2 + len(outputs)

    @nki.jit
    def kernel(point, direction):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=point)
        nisa.dma_copy(dst=slots[1], src=direction)
        _ray_extra.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return kernel, cx


def check(actual, expected):
    from neuron_sim.runtime.layout_render import RAY_MISS_T
    from tests.support import kernel_contract_checks as _testing

    actual = actual.reshape(expected.shape)
    hits = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual) & (actual >= 0) & (actual < RAY_MISS_T), hits)
    np.testing.assert_array_equal(actual[~hits], RAY_MISS_T)
    _testing.assert_kernel_fields('ray', 'ray', {'ray_dist': actual[hits]}, {'ray_dist': expected[hits]})
    return np.abs(actual[hits]-expected[hits]).max(initial=0.)


def pack(*arrays):
    return tuple(np.ascontiguousarray(array, dtype='f').reshape(128, -1, 3, 1) for array in arrays)


def run(kernel, point, direction):
    import nki

    result = nki.simulate(kernel)(*pack(point, direction))
    return result if isinstance(result, tuple) else (result,)


@pytest.mark.simulator
@pytest.mark.parametrize(('point', 'direction', 'hits'), [
    ((3, .1, .2), (-2, 0, 0), True), ((.1, .3, -3), (0, 0, 2), True),
    ((.1, -.2, 0), (.8, .4, .1), True), ((1, 0, .2), (2, 0, .1), True),
    ((3, 0, 2), (-1, 0, .1), False)])
def test_cylinder(point, direction, hits):
    from tests.support import kernel_contract_checks as _testing

    kernel, _ = wrapper(None, ('cylinder',))
    point = np.tile(point, (128, 1)).astype('f')
    direction = np.float32(direction) * np.linspace(.7, 1.3, 128, dtype='f')[:, None]
    expected = ray_cylinder(SIZE[0], point, direction)
    assert np.all(np.isfinite(expected) == hits)
    with _testing.simulator_only():
        actual, = run(kernel, point, direction)
    check(actual, expected)


def rays(count):
    origins = [[.23, -.17, 2], [.1, -.13, -2], [-3, .17, .1], [-3, -.21, .72], [-3, 2., .15],
               [.1, .27, .15], [3, .1, .8], [.3, -2, .1], [.2, 3, .11], [0, 0, 1]]
    vectors = [[.04, .02, -2], [0, 0, 2], [2, .01, 0], [1, .03, 0], [1, 0, 0], [0, 0, -2],
               [-1, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 0]]
    rng = np.random.default_rng(104)
    index = np.arange(count) % len(vectors)
    point = np.float32(origins)[index] + rng.uniform(-.015, .015, (count, 3)).astype('f')
    return point, np.float32(vectors)[index] * rng.uniform(.8, 1.2, (count, 1)).astype('f')


def reference(terrain, point, direction):
    return ray_hfield(terrain, 0, terrain.hfield_size[0], point, direction)


@pytest.mark.simulator
def test_hfield():
    from tests.support import kernel_contract_checks as _testing

    terrain = model(16, 16)
    kernel, _ = wrapper(terrain, ('terrain',))
    point, direction = rays(128)
    expected = reference(terrain, point, direction)
    assert np.isfinite(expected[:4]).all() and not np.isfinite(expected[4])
    assert point[3, 0] + expected[3]*direction[3, 0] > -.5
    with _testing.simulator_only():
        actual, = run(kernel, point, direction)
    check(actual, expected)


@pytest.mark.simulator
def test_rounded_entry():
    terrain = model(16, 16, flat=True)
    kernel, _ = wrapper(terrain, ('terrain',))
    point = np.tile([[.4, .3, 2], [.13333334, .3, 2], [.6666667, .3, 2], [0, .3, 2]], (32, 1)).astype('f')
    direction = np.tile([0, 0, -1], (128, 1)).astype('f')
    expected = reference(terrain, point, direction)
    np.testing.assert_allclose(expected, 1.375)
    check(run(kernel, point, direction)[0], expected)


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(1, 1), (23, 2), (2, 126)])
def test_rectangles(shape):
    terrain = model(*shape, flat=shape == (1, 1))
    kernel, _ = wrapper(terrain, ('terrain',))
    rng = np.random.default_rng(104)
    point = rng.uniform([-2.5, -1.9, -.6], [2.5, 1.9, 2], (128, 3)).astype('f')
    direction = rng.normal(size=point.shape).astype('f')
    expected = reference(terrain, point, direction)
    assert 0 < np.isfinite(expected).sum() < len(point)
    check(run(kernel, point, direction)[0], expected)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_padding(nenv):
    terrain = model(4, 5)
    group = 4
    kernel, _ = wrapper(terrain, ('cylinder', 'terrain'), group)
    point, direction = (value.reshape(128, nenv, 3) for value in rays(128*nenv))
    references = (ray_cylinder(SIZE[0], point, direction), reference(terrain, point, direction))
    for start in range(0, nenv, group):
        count = min(group, nenv - start)
        indices = np.where(np.arange(group) < count, start + np.arange(group), 0)
        padded = [value[:, indices].copy() for value in (point, direction)]
        before = run(kernel, *padded)
        for result, expected in zip(before, references, strict=True):
            check(result[:, :count], expected[:, start:start+count])
        if count < group:
            for value in padded:
                value[:, count:] = 0.
            for normal, changed in zip(before, run(kernel, *padded), strict=True):
                np.testing.assert_array_equal(normal[:, :count], changed[:, :count])


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra
    from neuron_sim.runtime import conv as _conv

    terrain = model(63, 65)
    assert _ray_extra.build(terrain).shape == (63, 65)
    with pytest.raises(_conv.CapacityError, match=r'64x65.*129.*128'):
        _ray_extra.build(model(64, 65))
    with pytest.raises(_conv.CapacityError, match='bytes/partition'):
        wrapper(terrain, ('terrain',), 256)
    for group in (1, 4):
        for count, kinds in ((16, ('cylinder',)), (16, ('terrain',)), (8, ('cylinder', 'terrain'))):
            _, cx = wrapper(model(count, count), kinds, group)
            assert cx.peak <= _conv.CAPACITY


@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 4])
def test_combined_trn2(tmp_path, group):
    terrain = model(8, 8)
    kernel, _ = wrapper(terrain, ('cylinder', 'terrain'), group)
    point, direction = rays(128*group)
    compiler = compiled.fresh()
    neff, result = compiler.compile_trn2(kernel, *pack(point, direction), artifacts_dir=str(tmp_path),
                                         simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    check(result[0], ray_cylinder(SIZE[0], point, direction))
    check(result[1], reference(terrain, point, direction))
