"""Independent dry-axis energy, projected-ray angles and virtual work, then the kernel against the reference.

The kernel cases compare resident membrane and seam fields on both CPU verification levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_hygro_seam.reference import BINDING, ClothHygroSeam, cloth_hygro_seam
from tests.support import compiled
from tests.support.chip_probe import resources

FACES = np.array([[0, 1, 2], [3, 1, 0], [1, 3, 4]])
SEAMS = np.array([[0, 1, 0, 1], [1, 3, 1, 2]])
POINTS = np.array([[0., 0., 0.], [1., 0., 0.], [.25, 1., 0.], [.25, -1., -.5], [1.5, -1., -.25]])
UV = np.array([[[0., 0.], [.8, .6], [-.4, .95]], [[1., .25], [0., 1.], [0., 0.]],
               [[0., 0.], [1.25, 0.], [.5, 1.]]])
ALPHA = np.array([[.25, -.125], [-.25, .375], [.125, .25]])
MODULI = np.array([[1., 2., .5], [2., 1., .75], [1.5, 1., .25]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, difference=False):
    limit = 16 * np.finfo(np.float32).eps if actual.dtype == np.float32 else (1e-10 if difference else 1e-14)
    expected = np.asarray(expected, float)
    ratio = np.abs(actual.astype(float) - expected) / (limit * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def evaluate(points, water, seams=SEAMS, **kwargs):
    return cloth_hygro_seam(UV.astype(points.dtype), points, FACES, seams, water, *ALPHA.T, *MODULI.T,
                            coupling=1.25, stiffness=.75, **kwargs)


def material(points, water, dry):
    stretch = 1 + water[..., None] * ALPHA
    basis = dry[:, 1:] - dry[:, :1]
    wet = basis * stretch[..., None, :]
    lengths = np.sum(wet**2, axis=-1)
    cross = (lengths.sum(axis=-1) - np.sum((wet[..., 0, :] - wet[..., 1, :])**2, axis=-1)) / 2
    metric = np.stack((lengths[..., 0], cross, cross, lengths[..., 1]), axis=-1).reshape(*water.shape, 2, 2)
    triangles = points[:, FACES]
    axes = np.linalg.solve(basis, triangles[:, :, 1:] - triangles[:, :, :1])
    axial = (np.sum(axes**2, axis=-1) - stretch**2) / 2
    shear = np.sum(axes[..., 0, :] * axes[..., 1, :], axis=-1)
    energy = (np.sum(MODULI[:, :2] * axial**2, axis=-1) + MODULI[:, 2] * shear**2) * abs(np.linalg.det(basis)) / 4
    return metric, energy


def bending(points, water, dry):
    angles, targets = [], []
    for start, end, left, right, first, second in ((0, 1, 0, 1, 2, 3), (1, 3, 1, 2, 0, 4)):
        origin = points[:, start]
        axis = points[:, end] - origin
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        rays = points[:, [first, second]] - origin[:, None]
        rays -= np.sum(rays * axis[:, None], axis=-1, keepdims=True) * axis[:, None]
        before, after = rays[:, 0], -rays[:, 1]
        angles.append(np.arctan2(np.sum(np.cross(before, after) * axis, axis=-1), np.sum(before * after, axis=-1)))
        ratios = []
        for face in (left, right):
            coords = dict(zip(FACES[face], dry[face], strict=True))
            along, across = coords[end] - coords[start]
            weight = along**2 / (along**2 + across**2)
            warp, weft = (1 + water[:, face, None] * ALPHA[face]).T
            ratios.append(np.sqrt(weight * warp**2 + (1 - weight) * weft**2))
        targets.append(1.25 * (ratios[1] - ratios[0]))
    angle, target = np.stack(angles, axis=1), np.stack(targets, axis=1)
    return angle, target, .375 * (angle - target)**2


@pytest.mark.parametrize('count', [1, 7, 129])
def test_virtual_work(dtype, count):
    rng = np.random.default_rng(5050)
    points = (POINTS + rng.normal(0, .04, (count, 5, 3))).astype(dtype)
    water = rng.uniform(0, .8, (count, 3)).astype(dtype)
    released = np.arange(count)[:, None] % 4 == np.array([1, 2])
    result = evaluate(points, water, released=released, fixed=[True, False, False, True, False])
    assert BINDING.writes == ClothHygroSeam._fields
    assert all(field.dtype == dtype for field in result if field.dtype != np.bool_)
    np.testing.assert_array_equal(result.valid, ~released)
    assert result.face_valid.all()
    dry = UV.astype(dtype).astype(float)
    positions, ratios = points.astype(float), water.astype(float)
    metric, membrane = material(positions, ratios, dry)
    angle, target, energy = bending(positions, ratios, dry)
    check(result.reference_metric, metric)
    check(result.membrane_energy, membrane)
    check(result.angle, np.where(released, 0, angle))
    check(result.natural_angle, np.where(released, 0, target))
    check(result.bending_energy, np.where(released, 0, energy))
    for field in result[4:9]:
        np.testing.assert_array_equal(field[released], 0)
    np.testing.assert_array_equal(result.reaction[:, [0, 3]], -result.node_force[:, [0, 3]])
    np.testing.assert_array_equal(result.reaction[:, [1, 2, 4]], 0)
    check(result.node_force.sum(axis=1), 0)
    check(np.cross(points, result.node_force).sum(axis=1), 0)
    axis = positions[:, SEAMS[:, 1]] - positions[:, SEAMS[:, 0]]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    moment = (.75 * (angle - target) * ~released)[..., None] * axis
    check(result.moment, np.stack((moment, -moment), axis=2))
    nodes = np.array([[[0, 1, 2], [0, 1, 3]], [[1, 3, 0], [1, 3, 4]]])
    check(np.cross(points[:, nodes], result.seam_force).sum(axis=3), np.stack((moment, -moment), axis=2))

    def total(state):
        stretch = material(state, ratios, dry)[1]
        bend = bending(state, ratios, dry)[2]
        return stretch.sum(axis=1) + (bend * ~released).sum(axis=1)

    step = 2.**-13
    expected = np.empty_like(positions)
    for node, component in np.ndindex(5, 3):
        delta = np.zeros_like(positions)
        delta[:, node, component] = step
        expected[:, node, component] = (total(positions + 2*delta) - total(positions - 2*delta)
                                       - 8*(total(positions + delta) - total(positions - delta))) / (12*step)
    check(result.node_force, expected, difference=True)


@pytest.mark.parametrize('water', [(0, 0), (.5, .5), (.75, .25), (0, 1)])
def test_reference_swap_sides(dtype, water):
    points = POINTS[None].astype(dtype)
    moisture = np.array([[*water, 0]], dtype)
    target = 1.25 * (1 + .375*water[1] - np.hypot(.8*(1 + .25*water[0]), .6*(1 - .125*water[0])))
    for sign, sides in ((1, [0, 1]), (-1, [1, 0])):
        result = evaluate(points, moisture, np.array([[0, 1, *sides]]))
        check(result.natural_angle, sign * target)
        check(result.angle, sign * np.arctan(.5))
        torque = sign * .75 * (np.arctan(.5) - target)
        check(result.moment, [[[[torque, 0, 0], [-torque, 0, 0]]]])


@pytest.mark.parametrize('released', [False, True])
def test_flat_loads(dtype, released):
    dry = np.array([[0, 0], [1, 0], [0, 1], [0, -1]], dtype)
    points = np.pad(dry, ((0, 0), (0, 1)))[None]
    result = cloth_hygro_seam(dry, points, FACES[:2], SEAMS[:1], np.array([[1, 0]], dtype),
                              .25, 0, 2, 1, 1, 1, 1, released=released)
    tension = 9/32
    lift = 0 if released else .25
    np.testing.assert_array_equal(result.face_force[0, 0], [[-tension, 0, 0], [tension, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.face_force[0, 1], 0)
    np.testing.assert_array_equal(result.node_force[0], [[-tension, 0, -2*lift], [tension, 0, 0],
                                                         [0, 0, lift], [0, 0, lift]])


def test_wet_dry_cycle(dtype):
    points = POINTS[None].astype(dtype)
    dry = POINTS[:, :2].astype(dtype)
    for level in (0, .5, 1, 1, .25, 0):
        water = np.full((1, 3), level, dtype)
        result = cloth_hygro_seam(dry, points, FACES, SEAMS[:1], water, .25, -.125, 1, 1, 1, 2, 1)
        np.testing.assert_array_equal(result.natural_angle, 0)
        np.testing.assert_array_equal(result.reference_metric[0, 0, 0, 0], (1 + level/4)**2)
        np.testing.assert_array_equal(dry, POINTS[:, :2])


@pytest.mark.parametrize('case', ['release', 'edge', 'tip', 'moisture', 'disabled', 'dry'])
def test_independent_membranes(dtype, case):
    points = POINTS[None].astype(dtype)
    water = np.full((1, 3), .5, dtype)
    dry = UV.astype(dtype)
    if case == 'edge':
        points[:, 1] = points[:, 0]
    if case == 'tip':
        points[:, 2] = points[:, 1] / 2
    if case == 'moisture':
        water[:, 0] = np.nan
    if case == 'dry':
        dry[0, 2] = dry[0, 0]
    result = cloth_hygro_seam(dry, points, FACES, SEAMS[:1], water, *ALPHA.T, *MODULI.T, 2, 1,
                              enabled=[case != 'disabled', True, True], released=case == 'release')
    assert not result.valid.any()
    for field in result[4:9]:
        np.testing.assert_array_equal(field, 0)
    first = case in ('edge', 'tip', 'release')
    np.testing.assert_array_equal(result.face_valid, [[first, True, True]])
    if not first:
        for field in result[:3]:
            np.testing.assert_array_equal(field[:, 0], 0)
    expected = np.zeros_like(points)
    for face, triangle in enumerate(FACES):
        expected[:, triangle] += result.face_force[:, face]
    assert np.isfinite(expected).all() and np.any(expected)
    np.testing.assert_array_equal(result.node_force, expected)


@pytest.mark.parametrize('sign', [-1, 1])
def test_wrapped_error(dtype, sign):
    points = POINTS[None].astype(dtype)
    points[0, 3] = [.25, 1, -.25*sign]
    result = evaluate(points, np.zeros((1, 3), dtype), SEAMS[:1], rest_angle=-3*sign)
    check(result.angle, sign * (np.pi - np.arctan(.25)))
    check(result.moment[0, 0, 0, 0], .75 * sign * (3 - np.pi - np.arctan(.25)))


@pytest.mark.parametrize('row', [[0, 2, 0, 1], [0, 1, 1, 1], [1, 1, 0, 1]])
def test_invalid_topology(row):
    with pytest.raises(ValueError):
        evaluate(POINTS[None], np.zeros((1, 3)), np.array([row]))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from tests.support.kernel_contract_checks import simulator_only

    def run(program, *args):
        assert program.reads == BINDING.reads and program.writes == BINDING.writes
        assert set(BINDING.reads) <= set(program.input_names)
        assert 0 < program.sbuf_peak <= 212984
        if request.param == 'nki':
            with simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            folder = tmp_path_factory.mktemp('hygro')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= 212984
            assert report['instructions']['DMA'] == program.instructions['DMA']
        for name, value in zip(program.output_names, outputs, strict=True):
            if name in ('valid', 'face_valid'):
                assert value.dtype == np.int32 and np.isin(value, (0, 1)).all()
            else:
                assert value.dtype == np.float32
        return outputs

    return run


def _inputs(count):
    position = np.broadcast_to(POINTS, (count, *POINTS.shape)).astype(np.float32)
    moisture = np.broadcast_to([.125, .75, .375], (count, 3)).astype(np.float32)
    return dict(reference=UV.astype(np.float32), position=position, faces=FACES, seams=SEAMS.copy(),
                moisture=moisture, alpha_warp=ALPHA[:, 0], alpha_weft=ALPHA[:, 1], warp=MODULI[:, 0],
                weft=MODULI[:, 1], shear=MODULI[:, 2], coupling=1.25, stiffness=.75,
                fixed=np.array([True, False, False, True, False]))


def _compare(inputs, result):
    expected = cloth_hygro_seam(**inputs)
    assert result._fields == expected._fields == BINDING.writes
    sums = np.zeros(expected.node_force.shape, np.float64)
    np.add.at(sums, (slice(None), inputs['faces']), np.abs(expected.face_force.astype(float)))
    for index, (start, end, left, right) in enumerate(inputs['seams']):
        for side, face in enumerate((left, right)):
            tip, = set(inputs['faces'][face]) - {start, end}
            sums[:, [start, end, tip]] += np.abs(expected.seam_force[:, index, side].astype(float))
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == target.dtype and actual.shape == target.shape
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target, err_msg=name)
            continue
        assert np.isfinite(actual).all(), name
        if name in ('node_force', 'reaction'):
            scale = sums
            np.testing.assert_array_equal(actual[~sums.any(axis=-1)], 0.)
        else:
            active = expected.face_valid if name in BINDING.writes[:3] else expected.valid
            np.testing.assert_array_equal(actual[~active], 0., err_msg=name)
            scale = np.abs(target.astype(float))
        ratio = np.abs(actual.astype(float) - target) / ((1 + scale) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, (name, ratio.max())
    fixed = np.broadcast_to(inputs['fixed'], sums.shape[:2])
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0.)


def _check(launch, inputs, group=1):
    from neuron_sim.cloth.seams.cloth_hygro_seam import kernel

    result = kernel.cloth_hygro_seam(**inputs, G=group, launch=launch)
    _compare(inputs, result)
    return result


def test_shared_nodes(launch):
    result = _check(launch, _inputs(1))
    assert result.valid.all() and np.all(result.bending_energy > 0)
    np.testing.assert_array_equal(result.moment[:, :, 0], -result.moment[:, :, 1])


def test_kernel_swap_sides(launch):
    inputs = _inputs(7)
    inputs['seams'][:, 2:] = inputs['seams'][:, 3:1:-1]
    inputs['position'][:, 3, 2] = np.linspace(-.75, .75, 7)
    _check(launch, inputs)


def test_reverse_water(launch):
    inputs = _inputs(7)
    inputs.update(reference=POINTS[:, :2].astype(np.float32), alpha_warp=.25, alpha_weft=-.125)
    inputs['moisture'][:, 0] = np.linspace(0., 1., 7)
    inputs['moisture'][:, 1] = inputs['moisture'][::-1, 0]
    result = _check(launch, inputs)
    assert result.natural_angle[0, 0] > 0 > result.natural_angle[-1, 0]


def test_cycle(launch):
    inputs = _inputs(7)
    inputs['moisture'] *= np.array([0., .5, 1., 0., 1., .5, 0.])[:, None]
    result = _check(launch, inputs)
    for field in result:
        np.testing.assert_array_equal(field, field[::-1])
        np.testing.assert_array_equal(field[0], field[3])


def test_collapsed_frames(launch):
    inputs = _inputs(7)
    points = inputs['position']
    points[0, 1] = points[0, 0]
    points[1, 2] = [.125, 0., 0.]
    points[2, 3] = [.5, 0., 0.]
    points[3, 4] = points[3, 1]
    result = _check(launch, inputs)
    assert result.face_valid.all() and not result.valid[:3, 0].any()


def test_invalid_material(launch):
    inputs = _inputs(7)
    inputs['reference'][2, 2] = inputs['reference'][2, 0]
    inputs['moisture'][:4, 1] = [-1., np.nan, np.inf, 4.]
    inputs['position'][4, 2] = np.nan
    inputs['enabled'] = np.ones((7, 3), bool)
    inputs['enabled'][5, 0] = False
    result = _check(launch, inputs)
    assert not result.valid[:6].any() and result.valid[6, 0]


def test_release(launch):
    inputs = _inputs(7)
    inputs['released'] = np.arange(7)[:, None] % [2, 3] == 0
    inputs['stiffness'] = np.where(inputs['released'], np.nan, .75)
    result = _check(launch, inputs)
    np.testing.assert_array_equal(result.valid, ~inputs['released'])
    np.testing.assert_array_equal(result.face_force[0], result.face_force[1])


def test_wrap(launch):
    inputs = _inputs(7)
    inputs['rest_angle'] = np.array([-12., -4., -3., 0., 3., 4., 21.])[:, None]
    inputs['position'][:, 3, 1] = 1.
    inputs['position'][:, 3, 2] = np.linspace(-.25, .25, 7)
    _check(launch, inputs)


def test_tail(launch):
    inputs = _inputs(129)
    rng = np.random.default_rng(150)
    inputs['moisture'][:] = rng.uniform(0, 1, (129, 3))
    inputs['position'] += rng.uniform(-.05, .05, (129, 5, 3))
    inputs['fixed'] = rng.random((129, 5)) < .5
    inputs['released'] = rng.random((129, 2)) < .25
    inputs['enabled'] = rng.random((129, 3)) > .1
    _check(launch, inputs, group=2)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['direction', 'endpoint', 'history'])
def test_nki_mutation(monkeypatch, fault):
    from neuron_sim.cloth.seams.cloth_hygro_seam import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _inputs(7)
    inputs['moisture'][1::2] = 0.
    original = kernel._accumulate

    def missing_end(cx, total, indices, forces):
        if indices.ndim == 3:
            partial = cx.binary('copy', forces)
            cx.issue('fill', partial.cols(12, 3), partial.cols(12, 3), 0.)
            original(cx, total, indices, partial)
            cx.release(partial)
            return
        original(cx, total, indices, forces)

    if fault == 'endpoint':
        monkeypatch.setattr(kernel, '_accumulate', missing_end)

    def corrupt(program, *args):
        tiles = dict(zip(program.input_names, args, strict=True))
        if fault == 'direction':
            tiles['material'][..., :2] = tiles['material'][..., 1::-1].copy()
        if fault == 'history':
            tiles['moisture'][1:] += tiles['moisture'][:-1].copy()
        with simulator_only():
            return program.simulate_batch(*args)

    result = kernel.cloth_hygro_seam(**inputs, launch=corrupt)
    with pytest.raises(AssertionError, match='node_force' if fault == 'endpoint' else 'reference_metric'):
        _compare(inputs, result)
