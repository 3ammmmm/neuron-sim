"""Closed-form screen limits and projected-area integration on moving meshes.

Two-level checks of cloth permeability on mixed, changing batches.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_permeability.reference import cloth_permeability
from neuron_sim.cloth.loads.cloth_permeability.reference import cloth_permeability as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def plane(dtype):
    position = np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0]]], dtype=dtype)
    velocity = np.array([[[0, 3, -1], [3, 0, 1], [0, 0, 3]]], dtype=dtype)
    return position, velocity, np.array([[0, 1, 2]])


@pytest.mark.parametrize('jump, speed, opening, impedance, flux, force', [
    (8, 1, 0, 2, 0, 24),
    (8, 1, 1, 2, 12, 0),
    (8, 1, 0.25, 2, 3, 18),
    (8, 1, 0.25, 4, 1.5, 18),
    (-8, 1, 0.25, 2, -3, -18),
    (0, 1, 0.5, 2, 0, 0),
    (0, 3, 0.5, 2, 3, 6),
    (0, -1, 0.5, 2, -3, -6),
    (4, -1, 0.5, 2, 0, 0),
    (4, -3, 0.5, 2, -3, -6),
])
def test_screen(plane, jump, speed, opening, impedance, flux, force):
    result = cloth_permeability(*plane, 11 + jump, 11, [7, 0, speed + 2], [0, -5, speed - 2], opening, impedance)
    assert result.valid.item() and result.area.item() == 3
    assert result.pressure_jump.item() == jump
    assert result.flux.item() == flux
    np.testing.assert_array_equal(result.normal[0, 0], [0, 0, 1])
    np.testing.assert_array_equal(result.face_velocity[0, 0], [1, 1, 1])
    np.testing.assert_array_equal(result.face_force[0, 0], [0, 0, force])
    np.testing.assert_array_equal(result.node_force, np.full_like(plane[0], [0, 0, force / 3]))
    np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('swap, flip, flux, force', [
    (False, False, 9, 18), (True, False, -3, -6),
    (False, True, 3, -6), (True, True, -9, 18),
])
def test_orientation(plane, swap, flip, flux, force):
    position, velocity, faces = plane
    minus, plus = (9, [1, 0, 5]), (1, [0, 3, 1])
    if swap:
        minus, plus = plus, minus
    result = cloth_permeability(position, velocity, faces[:, ::-1] if flip else faces,
                                minus[0], plus[0], minus[1], plus[1], 0.5, 2, fixed=True)
    assert result.flux.item() == flux
    np.testing.assert_array_equal(result.face_force[0, 0], [0, 0, force])
    np.testing.assert_array_equal(result.reaction, np.full_like(position, [0, 0, -force / 3]))


def test_masked_faces(plane):
    position, velocity, _ = plane
    position = np.concatenate([position, 2 * position[:, 1:2]], axis=1)
    velocity = np.concatenate([velocity, np.full_like(velocity[:, :1], np.nan)], axis=1)
    faces = np.array([[0, 1, 2], [0, 1, 3], [2, 2, 1], [0, 3, 2]])
    with np.errstate(all='raise'):
        result = cloth_permeability(position, velocity, faces, [4, np.nan, 1, 2], 0, [0, 0, 1], [0, 0, 1],
                                    0.5, [2, 0, 0, 0], active=[True, True, True, False])
    np.testing.assert_array_equal(result.valid, [[True, False, False, False]])
    for field in result[:6]:
        np.testing.assert_array_equal(field[:, 1:], 0)
    np.testing.assert_array_equal(result.node_force[0, :, 2], [2, 2, 2, 0])
    np.testing.assert_array_equal(result.node_force[..., :2], 0)


def _check(actual, reference, scale=None):
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + scale)
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert ratio.max() <= 1, ratio.max()
    return ratio.max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_area_integral(dtype, count):
    rng = np.random.default_rng(816)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]])
    base = [[0, 0, 0], [3, 1, 0], [-1, 2, 1], [0, -1, 2], [4, 4, 4]]
    position = (base + rng.uniform(-0.25, 0.25, (count, 5, 3))).astype(dtype)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    pressures = rng.uniform(-2, 2, (2, count, 3)).astype(dtype)
    flows = rng.uniform(-1, 1, (2, count, 3, 3)).astype(dtype)
    opening = rng.uniform(0, 1, (count, 3)).astype(dtype)
    impedance = rng.uniform(1, 3, (count, 3)).astype(dtype)
    fixed = (np.arange(count)[:, None] + np.arange(5)) % 3 == 0
    result = cloth_permeability(position, velocity, faces, *pressures, *flows, opening, impedance, fixed)
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert all(field.dtype == dtype for field in result[:-1])
    points = position.astype(np.float64)[:, faces]
    edge, side = points[:, :, 1] - points[:, :, 0], points[:, :, 2] - points[:, :, 0]
    area = 0.5 * np.sqrt((edge**2).sum(-1) * (side**2).sum(-1) - (edge * side).sum(-1)**2)
    projected = []
    for first, second in [(1, 2), (2, 0), (0, 1)]:
        horizontal, vertical = points[..., first], points[..., second]
        projected.append(0.5 * (horizontal * (np.roll(vertical, -1, 2) - np.roll(vertical, 1, 2))).sum(2))
    vector = np.stack(projected, axis=-1)
    weights = (np.arange(5)[:, None, None] == faces).any(2) / 3
    centroid = weights.T @ velocity.astype(np.float64)
    jump = np.subtract(*pressures.astype(np.float64))
    relative = flows.astype(np.float64).mean(0) - centroid
    swept = (relative * vector).sum(-1)
    flux = opening * (swept + jump * area / impedance)
    residual = (1 - opening.astype(np.float64)) * (jump + impedance * swept / area)
    force = residual[..., None] * vector
    nodes = weights @ force
    ratios = [_check(actual, expected) for actual, expected in zip(
        result[:6], (area, vector / area[..., None], centroid, jump, flux, force), strict=True)]
    ratios.append(_check(result.node_force, nodes, weights @ np.abs(force)))
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.node_force[:, 4], 0)


@pytest.mark.parametrize('opening, impedance', [(-0.1, 1), (1.1, 1), (0.5, 0), (0.5, -1)])
def test_bad_parameters(plane, opening, impedance):
    with pytest.raises(ValueError, match='porosity'):
        cloth_permeability(*plane, 0, 0, [0, 0, 0], [0, 0, 0], opening, impedance)


FACES = np.array([[0, 1, 2], [2, 1, 3], [3, 0, 1]])
CASES = ('sealed', 'open', 'reverse', 'zero_jump', 'moving', 'inactive', 'collapsed', 'shared',
         'all_fixed', 'free', 'mixed', 'orientation', 'coflow', 'impedance', 'masked_nan', 'tilted', 'tail')


def _frame(count, frame):
    from neuron_sim.cloth.loads.cloth_permeability import kernel

    rng = np.random.default_rng(116 + frame)
    base = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 1], [3, 3, 3]], np.float32)
    position = (base + rng.uniform(-.2, .2, (count, 5, 3))).astype(np.float32)
    velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
    shape = (count, 3)
    minus, plus = rng.uniform(-2, 2, (2, *shape)).astype(np.float32)
    left, right = rng.uniform(-1, 1, (2, *shape, 3)).astype(np.float32)
    opening = rng.random(shape, dtype=np.float32)
    resistance = rng.uniform(.5, 3, shape).astype(np.float32)
    fixed = rng.random((count, 5)) < .5
    active = np.ones(shape, bool)
    for index, name in enumerate(CASES):
        rows = slice(8 * index, 8 * (index + 1))
        if name == 'sealed':
            opening[rows] = 0
        elif name == 'open':
            opening[rows] = 1
        elif name == 'reverse':
            minus[rows], plus[rows] = -4, 4
        elif name == 'zero_jump':
            plus[rows] = minus[rows]
        elif name == 'moving':
            left[rows] = right[rows] = 0
        elif name == 'inactive':
            active[rows] = False
            position[rows] = np.nan
        elif name == 'collapsed':
            position[rows, 2] = position[rows, 1]
            velocity[rows, 2] = np.nan
            resistance[rows, :2] = 0
        elif name == 'shared':
            fixed[rows, 1] = True
            opening[rows] = [.1, .2, .3]
        elif name == 'all_fixed':
            fixed[rows] = True
        elif name == 'free':
            fixed[rows] = False
        elif name == 'mixed':
            active[rows, frame] = False
        elif name == 'orientation':
            position[rows, [1, 2]] = position[rows, [2, 1]]
        elif name == 'coflow':
            velocity[rows] = left[rows] = right[rows] = [1, -1, 2]
        elif name == 'impedance':
            resistance[rows] = [.25, 1, 4]
        elif name == 'masked_nan':
            active[rows, 2] = False
            minus[rows, 2] = opening[rows, 2] = np.nan
            right[rows, 2] = np.inf
        elif name == 'tilted':
            position[rows, 3, 2] += 1
        elif name == 'tail':
            position[rows] = base
            velocity[rows] = 0
            minus[rows] = plus[rows] = 1
            left[rows] = right[rows] = [0, 0, 2 - 4 * frame]
            opening[rows] = .25 + .5 * frame
            resistance[rows] = 2
            fixed[rows] = True
            active[rows, 1:] = False
    return dict(zip(kernel.BINDING.reads, (position, velocity, minus, plus, left, right, opening,
                                           resistance, fixed, active), strict=True))


def _kernel_check(actual, expected, fixed, faces):
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    scale = np.zeros_like(expected.node_force, dtype=np.float64)
    for face, indices in enumerate(faces):
        for vertex in indices:
            scale[:, vertex] += np.abs(expected.face_force[:, face].astype(np.float64)) / 3
    maximum = 0.
    for name in expected._fields[:-1]:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == np.float32 and got.shape == ref.shape
        magnitude = scale if name in ('node_force', 'reaction') else np.abs(ref.astype(np.float64))
        bound = 16 * np.finfo(np.float32).eps * (1 + magnitude)
        ratio = np.max(np.abs(got.astype(np.float64) - ref) / bound)
        assert ratio <= 1, (name, ratio)
        maximum = max(maximum, ratio)
        if name not in ('node_force', 'reaction'):
            np.testing.assert_array_equal(got[~expected.valid], 0)
    np.testing.assert_array_equal(actual.reaction, np.where(fixed[..., None], -actual.node_force, 0))


def _compiled(program, data, directory):
    from neuron_sim.cloth.loads.cloth_permeability import kernel

    tools = compiled.namespace()
    count = len(data['position'])
    batches = []
    for batch, args in enumerate(program.batches(SimpleNamespace(nenv=count, **data))):
        path = directory / str(batch)
        path.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    fields = [np.concatenate(parts, axis=0)[:count, 0] for parts in zip(*batches, strict=True)]
    for index in (0, 3, 4, 8):
        fields[index] = fields[index].squeeze(-1)
    assert np.isin(fields[-1], [0., 1.]).all()
    fields[-1] = fields[-1].astype(bool)
    return kernel.ClothPermeability(*fields)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def frames(request, tmp_path_factory):
    from neuron_sim.cloth.loads.cloth_permeability import kernel
    from tests.support.kernel_contract_checks import simulator_only

    program = kernel.build(faces=FACES, vertices=5)
    results = []
    for frame in range(2):
        data = _frame(129, frame)
        expected = numpy_ref(faces=FACES, **data)
        if request.param == 'compiler':
            actual = _compiled(program, data, tmp_path_factory.mktemp('screen'))
        else:
            with simulator_only(), patch.object(kernel, 'build', return_value=program):
                actual = kernel.cloth_permeability(faces=FACES, **data)
        results.append((actual, expected, data['fixed']))
    return results


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_frames(frames, case):
    from neuron_sim.cloth.loads.cloth_permeability import kernel

    start = 8 * CASES.index(case)
    rows = slice(start, start + 8)
    for frame, (actual, expected, fixed) in enumerate(frames):
        if case == 'tail':
            assert expected.flux[-1, 0] == (.5, -1.5)[frame]
            np.testing.assert_array_equal(expected.face_force[-1, 0], [0, 0, (3, -1)[frame]])
        _kernel_check(kernel.ClothPermeability(*(field[rows] for field in actual)),
                      kernel.ClothPermeability(*(field[rows] for field in expected)), fixed[rows], FACES)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('width', [1, 2])
def test_nki_broadcast(count, width):
    from neuron_sim.cloth.loads.cloth_permeability import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _frame(count, 0)
    faces = np.array([[3, 2, 1], [1, 0, 3], [1, 1, 2]])
    data.update(pressure_plus=1., flow_minus=[1, 0, -1], porosity=.5, impedance=2.)
    with simulator_only():
        actual = kernel.cloth_permeability(faces=faces, G=width, **data)
    _kernel_check(actual, numpy_ref(faces=faces, **data), data['fixed'], faces)


@pytest.mark.simulator
def test_nki_inline():
    from neuron_sim.cloth.loads.cloth_permeability import kernel
    from neuron_sim.runtime.conv import Context

    cx = Context(1)
    inputs = [cx.temp(*shape[2:]) for shape in kernel.build(faces=FACES, vertices=5).shapes]
    before = cx.live
    outputs = kernel.emit(cx, FACES, *inputs)
    assert len(outputs) == 9 and cx.instructions['DMA'] == 0
    for tile in outputs:
        cx.release(tile)
    assert cx.live == before and not any(tile.slot in cx.free for tile in inputs)


@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7])
def test_compiler_small(count, tmp_path):
    from neuron_sim.cloth.loads.cloth_permeability import kernel

    data = _frame(count, 1)
    faces = np.array([[1, 2, 0], [0, 3, 1], [3, 2, 2]])
    data['porosity'][:] = [.3, .8, 1]
    actual = _compiled(kernel.build(faces=faces, vertices=5), data, tmp_path)
    _kernel_check(actual, numpy_ref(faces=faces, **data), data['fixed'], faces)


@pytest.mark.simulator
@pytest.mark.parametrize('name,value', [('porosity', -.1), ('porosity', 1.1), ('impedance', 0.), ('impedance', -1.)])
def test_nki_invalid_material(name, value):
    from neuron_sim.cloth.loads.cloth_permeability import kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _frame(1, 0)
    data[name] = value
    with pytest.raises(ValueError, match='porosity'), simulator_only():
        kernel.cloth_permeability(faces=FACES, **data)
