"""Analytic boundary tractions and independent side-length virtual work.

Exercise identical cut patterns in NKI and lowered trn2 instruction simulation.
"""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_prestress.reference import cloth_prestress
from neuron_sim.cloth.core.cloth_prestress.reference import cloth_prestress as numpy_ref
from tests.support import compiled as compiled_support

UV = np.array([[0, 0], [2, 0], [0, 1], [2, 1]])
FACES = np.array([[0, 1, 2], [3, 2, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected, *, difference=False, terms=None):
    expected = np.asarray(expected, dtype=float)
    bound = 16 * np.finfo(np.float32).eps
    if actual.dtype == np.float64:
        bound = 32 * np.finfo(float).eps ** (2/3 if difference else 1)
    scale = np.abs(expected) if terms is None else terms
    ratio = np.abs(actual.astype(float) - expected) / (bound * (1 + scale))
    assert ratio.max() <= 1, ratio.max()


@pytest.mark.parametrize('warp,weft,skew', [(1, 1, 0), (.5, .75, 0), (.75, .5, -.25), (1, 1, .5)])
def test_free_cut(dtype, warp, weft, skew):
    reference = UV.astype(dtype)
    position = np.column_stack((weft * UV[:, 1], np.ones(4), -warp * UV[:, 0] - skew * weft * UV[:, 1]))
    current = position[None].astype(dtype)
    reference.flags.writeable = current.flags.writeable = False
    result = cloth_prestress(reference, current, FACES, 3, 2, 1, warp, weft, skew, fixed=True)
    cross = warp * weft * skew
    metric = np.array([[warp**2, cross], [cross, weft**2 * (1 + skew**2)]])
    assert result.valid.all()
    _reference_check(result.target_metric, metric)
    _reference_check(result.strain, (metric - np.eye(2)) / 2)
    for field in result[2:-1]:
        _reference_check(field, 0)


@pytest.mark.parametrize('scales', [(1, 1), (.75, 1), (.875, .75), (1.25, .875)])
@pytest.mark.parametrize('angle', [0, .63, np.pi/2])
def test_rectangle(dtype, scales, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    axes = np.array([[cosine, -sine], [sine, cosine]])
    reference = (UV @ axes).astype(dtype)
    current = np.pad(UV, ((0, 0), (0, 1)))[None].astype(dtype)
    fixed = np.array([True, False, True, False])
    result = cloth_prestress(reference, current, FACES, 2, 1, .5, *scales, fixed=fixed)
    modes = (1 / np.square(scales) - 1) / 2
    tension = modes * [2, 1]
    traction = axes @ np.diag(tension / np.square(scales)) @ axes.T
    loads = np.zeros((1, 4, 3))
    loads[0, :, :2] = np.array([[.5, 1], [-.5, 1], [.5, -1], [-.5, -1]]) @ traction.T
    _reference_check(result.strain, 0)
    _reference_check(result.elastic_strain, np.diag(modes))
    _reference_check(result.tension, [*tension, 0])
    _reference_check(result.energy, tension @ modes / 2)
    _reference_check(result.node_force, loads)
    _reference_check(result.reaction[:, fixed], -loads[:, fixed])
    np.testing.assert_array_equal(result.reaction[:, ~fixed], 0)


def _side_energy(uv, points, parameters, *, current_area=False):
    warp, weft, skew = parameters[:, 0:1], parameters[:, 1:2], parameters[:, 2:3]
    du, dv = (np.roll(uv, -1, axis=0) - uv).T
    vertical = weft * dv
    horizontal = warp * du + skew * vertical
    system = np.stack((horizontal**2, vertical**2, horizontal * vertical), axis=-1)
    sides = np.roll(points, -1, axis=-2) - points
    changes = (np.sum(sides**2, axis=-1) - horizontal**2 - vertical**2) / 2
    modes = np.linalg.solve(system, changes[..., None])[..., 0]
    area = abs(du[0] * dv[1] - du[1] * dv[0]) / 2
    if current_area:
        area = np.linalg.norm(np.cross(sides[..., 0, :], sides[..., 1, :]), axis=-1) / 2
    return area * np.sum(parameters[:, 3:] * modes**2, axis=-1) / 2, modes


@pytest.mark.parametrize('count', [1, 7, 129])
def test_virtual_work(dtype, count):
    rng = np.random.default_rng(626)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    uv = np.array([[0, 0], [1.1, .15], [-.1, .9], [1, 1.2], [2, 0]], dtype=dtype)
    reference = uv[faces]
    reference.flags.writeable = False
    current = (np.pad(uv, ((0, 0), (0, 1))) + rng.normal(0, .08, (count, 5, 3))).astype(dtype)
    parameters = rng.uniform([.82, .85, -.2, .6, .7, .4], [1.1, 1.12, .2, 1.3, 1.4, .9], (count, 2, 6)).astype(dtype)
    fixed = rng.random((count, 5)) < .5
    fixed[:, 1] = True
    warp, weft, skew, *stiffness = np.moveaxis(parameters, -1, 0)
    result = cloth_prestress(reference, current, faces, *stiffness, warp, weft, skew, fixed)
    assert result.valid.shape == (count, 2) and result.valid.dtype == np.bool_ and result.valid.all()
    assert all(field.dtype == dtype for field in result[:-1])
    loads = np.zeros(current.shape)
    terms = np.zeros_like(loads)
    step = np.cbrt(np.finfo(float).eps)
    offsets = step * np.eye(9).reshape(9, 1, 3, 3)
    for index, nodes in enumerate(faces):
        cut = reference[index].astype(float)
        points = current[:, nodes].astype(float)
        params = parameters[:, index].astype(float)
        scaled_u, scaled_v, slope = params[:, :3].T
        mixed = scaled_u * scaled_v * slope
        metric = np.stack((scaled_u**2, mixed, mixed, scaled_v**2 * (1 + slope**2)), axis=-1)
        _reference_check(result.target_metric[:, index], metric.reshape(count, 2, 2))
        baseline = params.copy()
        baseline[:, :3] = [1, 1, 0]
        _, geometric = _side_energy(cut, points, baseline)
        _reference_check(result.strain[:, index], geometric[:, [0, 2, 2, 1]].reshape(count, 2, 2) / [[1, 2], [2, 1]])
        energy, modes = _side_energy(cut, points, params)
        _reference_check(result.energy[:, index], energy)
        _reference_check(result.tension[:, index], modes * params[:, 3:])
        _reference_check(result.elastic_strain[:, index],
                         modes[:, [0, 2, 2, 1]].reshape(count, 2, 2) / [[1, 2], [2, 1]])
        plus, _ = _side_energy(cut, points + offsets, params)
        minus, _ = _side_energy(cut, points - offsets, params)
        forces = ((minus - plus) / (2 * step)).T.reshape(count, 3, 3)
        _reference_check(result.face_force[:, index], forces, difference=True)
        loads[:, nodes] += forces
        terms[:, nodes] += np.abs(forces)
    _reference_check(result.node_force, loads, difference=True, terms=terms)
    _reference_check(result.reaction[fixed], -loads[fixed], difference=True, terms=terms[fixed])
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.node_force[:, 4], 0)


def test_current_area_counterexample(dtype):
    uv = UV[:3].astype(dtype)
    points = np.array([[[0, 0, 0], [3, 0, 0], [0, 1.25, 0]]], dtype=dtype)
    result = cloth_prestress(uv, points, FACES[:1], 2, 1, 1, .75, 1, .25)
    params = np.array([[.75, 1, .25, 2, 1, 1]])
    direction = np.array([[[0, 0, 0], [1, .5, 0], [.5, 1, 0]]])
    step = np.cbrt(np.finfo(float).eps)

    def derivative(current_area):
        plus, _ = _side_energy(uv, points + step * direction, params, current_area=current_area)
        minus, _ = _side_energy(uv, points - step * direction, params, current_area=current_area)
        return (plus - minus) / (2 * step)

    work = -np.sum(result.node_force * direction.astype(dtype), axis=(1, 2))
    _reference_check(work, derivative(False), difference=True)
    assert abs(work - derivative(True)).item() > 1


def test_reference_common_rotation(dtype):
    uv = UV.astype(dtype)
    current = np.array([[[0, 0, 0], [2, .25, 0], [0, 1, .25], [2, 1, -.25]]], dtype=dtype)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=dtype)
    material = (2, 1, .5, [.875, 1], [1, .75], [-.25, .125])
    original = cloth_prestress(uv, current, FACES, *material, fixed=True)
    moved = cloth_prestress(uv, current @ rotation + 3, FACES, *material, fixed=True)
    for before, after in zip(original[:5], moved[:5], strict=True):
        _reference_check(after, before)
    for before, after in zip(original[5:8], moved[5:8], strict=True):
        _reference_check(after, before @ rotation)


def test_degenerate_cut_and_collapsed_geometry(dtype):
    uv = UV[FACES].astype(dtype)
    uv[0, 2] = [1, np.finfo(dtype).eps]
    result = cloth_prestress(uv, np.zeros((1, 4, 3), dtype), FACES, 2, 1, .5, .75, 1, .25)
    np.testing.assert_array_equal(result.valid, [[False, True]])
    for field in result[:6]:
        np.testing.assert_array_equal(field[:, 0], 0)
    _reference_check(result.elastic_strain[:, 1], -.5 * np.eye(2))
    _reference_check(result.energy[:, 1], .375)
    np.testing.assert_array_equal(result.node_force, 0)


@pytest.mark.parametrize('params', [(0, 1, 0), (1, -1, 0), (1, 1, np.nan), (np.inf, 1, 0)])
def test_invalid_rest(dtype, params):
    with pytest.raises(ValueError):
        cloth_prestress(UV.astype(dtype), np.zeros((1, 4, 3), dtype), FACES, 1, 1, 1, *params)


CUT = UV.astype(np.float32)
FLAT = np.pad(CUT, ((0, 0), (0, 1)))


def _kernel_check(actual, expected):
    for name, result, reference in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        if name == 'valid':
            np.testing.assert_array_equal(result, reference)
            continue
        assert np.isfinite(result).all()
        error = np.abs(result.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float))))
        assert ratio.max() <= 1, (name, ratio.max())


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, monkeypatch, tmp_path):
    from neuron_sim.cloth.core.cloth_prestress import kernel
    from tests.support.kernel_contract_checks import simulator_only

    compiled = request.param == 'trn2'
    if compiled:
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        launches = []

        def launch(program, *args):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert np.isin(outputs[-1], [0, 1]).all()
            launches.append(neff)
            return outputs

        monkeypatch.setattr(kernel.Kernel, 'simulate_batch', launch)

    def evaluate(reference, current, faces, *material, fixed=False):
        expected = numpy_ref(reference, current, faces, *material, fixed=fixed)
        if compiled:
            previous = len(launches)
        with nullcontext() if compiled else simulator_only():
            result = kernel.cloth_prestress(reference, current, faces, *material, fixed=fixed)
        if compiled:
            assert len(launches) - previous == (len(current) + 127) // 128
        _kernel_check(result, expected)
        mask = np.broadcast_to(fixed, current.shape[:2])
        np.testing.assert_array_equal(result.reaction[mask], -result.node_force[mask])
        np.testing.assert_array_equal(result.reaction[~mask], 0)
        return result

    return evaluate


@pytest.mark.parametrize('count', [1, 129])
def test_free_contraction(run, count):
    warp = np.linspace(.5, .875, count, dtype=np.float32)[:, None]
    weft, skew = .75, -.25
    current = np.zeros((count, 4, 3), np.float32)
    current[..., 0] = weft * CUT[:, 1]
    current[..., 2] = -warp * CUT[:, 0] - skew * weft * CUT[:, 1]
    result = run(CUT, current, FACES, 3, 2, 1, warp, weft, skew)
    assert result.valid.all()
    np.testing.assert_array_equal(result.target_metric[:, 0, 1, 0], warp[:, 0] * weft * skew)
    for field in result[2:8]:
        np.testing.assert_allclose(field, 0, atol=16 * np.finfo(np.float32).eps, rtol=0)


@pytest.mark.parametrize('count', [1, 129])
def test_fixed_edge(run, count):
    current = np.broadcast_to(FLAT, (count, 4, 3))
    fixed = np.array([True, False, True, False])
    scales = np.array([.75, .875])
    result = run(CUT, current, FACES, 2, 1, .5, *scales, fixed=fixed)
    traction = (1 / scales**2 - 1) * [1, .5] / scales**2
    loads = np.array([[.5, 1], [-.5, 1], [.5, -1], [-.5, -1]]) * traction
    np.testing.assert_allclose(result.node_force[0, :, :2], loads, rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_materials(run, count):
    rng = np.random.default_rng(626)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    uv = np.array([[0, 0], [1.1, .15], [-.1, .9], [1, 1.2], [2, 0]], np.float32)
    reference = uv[faces]
    reference.flags.writeable = False
    current = (np.pad(uv, ((0, 0), (0, 1))) + rng.normal(0, .08, (count, 5, 3))).astype(np.float32)
    params = rng.uniform([.82, .85, -.2, .6, .7, .4], [1.1, 1.12, .2, 1.3, 1.4, .9], (count, 2, 6)).astype(np.float32)
    fixed = rng.random((count, 5)) < .5
    fixed[:, 1] = True
    warp, weft, skew, *stiffness = np.moveaxis(params, -1, 0)
    result = run(reference, current, faces, *stiffness, warp, weft, skew, fixed=fixed)
    shared = result.face_force[:, 0, 1] + result.face_force[:, 1, 0]
    np.testing.assert_array_equal(result.reaction[:, 1], -shared)
    np.testing.assert_array_equal(result.node_force[:, 4], 0)


@pytest.mark.parametrize('count', [1, 129])
def test_kernel_common_rotation(run, count):
    current = np.broadcast_to(FLAT, (count, 4, 3)).copy()
    current[:, 2, 2] = np.linspace(.125, .375, count, dtype=np.float32)
    rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], np.float32)
    material = (2, 1, .5, [.875, 1], [1, .75], [-.25, .125])
    before = run(CUT, current, FACES, *material, fixed=True)
    after = run(CUT, current @ rotation + 3, FACES, *material, fixed=True)
    rotated = before._replace(face_force=before.face_force @ rotation, node_force=before.node_force @ rotation,
                              reaction=before.reaction @ rotation)
    _kernel_check(after, rotated)


def test_swapped_axes(run):
    current = FLAT[None]
    original = numpy_ref(CUT, current, FACES, 3, 1, .5, .75, .875, .125, True)
    swapped = run(CUT, current, FACES, 1, 3, .5, .875, .75, .125, fixed=True)
    with pytest.raises(AssertionError, match='target_metric'):
        _kernel_check(swapped, original)
    for name in ('tension', 'node_force', 'reaction'):
        assert np.max(np.abs(getattr(swapped, name) - getattr(original, name))) > .1


def test_dynamic_frames(run, monkeypatch):
    from neuron_sim.cloth.core.cloth_prestress import kernel

    program = kernel.build(faces=FACES, vertices=4)
    monkeypatch.setattr(kernel, 'build', lambda **kwargs: program)
    current = np.broadcast_to(FLAT, (129, 4, 3))
    active = (3, 1, .5, [.8, .95], [.9, 1], [.25, -.125])
    fixed = np.arange(129)[:, None] % 3 == np.arange(4)
    first = run(CUT, current, FACES, *active, fixed=fixed)
    quiet = run(CUT, current, FACES, 3, 1, .5, fixed=~fixed)
    np.testing.assert_array_equal(quiet.node_force, 0)
    changed = run(CUT, current, FACES, *active, fixed=~fixed)
    np.testing.assert_array_equal(first.node_force, changed.node_force)
    np.testing.assert_array_equal(first.reaction + changed.reaction, -first.node_force)


def test_degenerate_and_collapsed(run):
    reference = CUT[FACES]
    reference[0, 2] = reference[0, 1]
    result = run(reference, np.zeros((1, 4, 3), np.float32), FACES, 2, 1, .5, .75, 1, .25, fixed=True)
    np.testing.assert_array_equal(result.valid, [[False, True]])
    for field in result[:6]:
        np.testing.assert_array_equal(field[:, 0], 0)
    np.testing.assert_array_equal(result.elastic_strain[0, 1], -.5 * np.eye(2))
