from itertools import count as counter
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_membrane_implicit.reference import cloth_membrane_implicit
from neuron_sim.cloth.core.cloth_membrane_implicit.reference import cloth_membrane_implicit as numpy_ref
from tests.support import compiled as compiled_support

FACE = np.array([[0, 1, 2]])
UV = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    ratios = []

    def compare(actual, expected):
        assert actual.dtype == dtype
        expected = np.asarray(expected, dtype=np.float64)
        assert actual.shape == expected.shape
        bound = (16 if dtype == np.float32 else 32) * np.finfo(dtype).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
        assert ratio <= 1, ratio
        ratios.append(ratio)

    yield compare


def _element(uv, points, moduli, viscosities):
    affine = np.column_stack((np.ones(3), uv))
    area = abs(np.linalg.det(affine)) / 2
    first, second = np.linalg.inv(affine)[1:]
    forms = [np.outer(first, first), np.outer(second, second),
             np.outer(first, second) + np.outer(second, first)]
    hessians = np.array([np.kron(form, np.eye(3)) for form in forms])
    derivatives = hessians @ points.ravel()
    strain = (derivatives @ points.ravel() - [1, 1, 0]) / 2
    force = np.zeros(9)
    tangent = np.zeros((9, 9))
    damping = np.zeros_like(tangent)
    for mode in range(3):
        outer = np.outer(derivatives[mode], derivatives[mode])
        force -= area * moduli[mode] * strain[mode] * derivatives[mode]
        tangent += area * moduli[mode] * (outer + strain[mode] * hessians[mode])
        damping += area * viscosities[mode] * outer
    return strain, force, tangent, damping


def _dense(uv, points, speeds, faces, mass, load, step, moduli, viscosities, fixed, target, active, rounds):
    inertia = np.repeat(mass, 3)
    matrix = np.diag(inertia)
    divisor = inertia.copy()
    force = np.zeros(points.size)
    for index, nodes in enumerate(faces):
        if not active[index]:
            continue
        _, local, tangent, damping = _element(uv[index], points[nodes], moduli[index], viscosities[index])
        rows = (3 * nodes[:, None] + np.arange(3)).ravel()
        force[rows] += local
        block = step**2 * tangent + step * damping
        matrix[np.ix_(rows, rows)] += block
        divisor[rows] += np.linalg.norm(block, ord=1, axis=1)
    rhs = inertia * speeds.ravel() + step * (load.ravel() + force)
    held = np.repeat(fixed, 3)
    free = ~held
    result = speeds.ravel().copy()
    result[held] = target.ravel()[held]
    reduced = matrix[np.ix_(free, free)]
    reduced_rhs = rhs[free] - matrix[np.ix_(free, held)] @ result[held]
    for _ in range(rounds):
        result[free] += (reduced_rhs - reduced @ result[free]) / divisor[free]
    residual = matrix @ result - rhs
    reaction = np.where(held, residual / step, 0)
    return [value.reshape(points.shape) for value in
            (force, rhs, residual, reaction, result, points.ravel() + step * result)]


@pytest.mark.parametrize('count, rounds', [(1, 0), (7, 1), (7, 4), (129, 8)])
def test_shared_edge_dense(dtype, check, count, rounds):
    rng = np.random.default_rng(310)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    uv = UV[faces].astype(dtype)
    uv[1] = uv[1] @ np.array([[0.75, -0.5], [0.5, 0.75]])
    shape = (count, 4, 3)
    points = np.pad(UV, ((0, 0), (0, 1))) + rng.uniform(-0.1, 0.1, shape)
    points = points.astype(dtype)
    speeds, load, target = rng.uniform(-0.4, 0.4, (3, *shape)).astype(dtype)
    mass = rng.uniform(0.7, 1.5, shape[:2]).astype(dtype)
    fixed = np.zeros_like(mass, dtype=bool)
    fixed[:, 0] = True
    fixed[1::3, 2] = True
    mass[::2, 0] = 0
    active = np.ones((count, 2), dtype=bool)
    active[2::4, 1] = False
    moduli = rng.uniform(0.25, 2, (count, 2, 3)).astype(dtype)
    stretch, shear = rng.uniform(0.1, 0.6, (2, count, 2)).astype(dtype)
    viscosities = np.stack((stretch, stretch, shear), axis=-1)
    step = 0.125
    result = cloth_membrane_implicit(uv, points, speeds, faces, mass, load, step, *np.moveaxis(moduli, -1, 0),
                                     stretch, shear, fixed=fixed, target_velocity=target, active=active,
                                     iterations=rounds)
    expected = [_dense(uv.astype(float), points[env].astype(float), speeds[env].astype(float), faces,
                       mass[env].astype(float), load[env].astype(float), step, moduli[env].astype(float),
                       viscosities[env].astype(float), fixed[env], target[env], active[env], rounds)
                for env in range(count)]
    for actual, reference in zip(result[5:], zip(*expected, strict=True), strict=True):
        check(actual, reference)
    np.testing.assert_array_equal(result.valid, active)
    np.testing.assert_array_equal(result.velocity[fixed], target[fixed])
    np.testing.assert_array_equal(result.position[fixed], (points + step * target)[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    if rounds == 0:
        np.testing.assert_array_equal(result.velocity[~fixed], speeds[~fixed])


@pytest.mark.parametrize('rotation', [[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[0.6, -0.8], [0.8, 0.6]]])
def test_oblique_directional_tangent(dtype, check, rotation):
    uv = (UV[:3] @ rotation).astype(dtype)
    points = np.array([[[0, 0, 0], [1.25, -0.25, 0.125], [0.5, 1, 0.25]]], dtype=dtype)
    speed = np.array([[[0.5, 0, -0.25], [-0.25, 0.125, 0], [0.25, 0.5, 0.125]]], dtype=dtype)
    moduli = (2, 0.5, 1.25)
    viscosity = (1, 1, 0.25)
    result = cloth_membrane_implicit(uv, points, speed, FACE, 1, np.zeros_like(points), 0.25, *moduli, 1, 0.25)
    coords, state, direction = uv.astype(float), points[0].astype(float), speed[0].astype(float)
    strain, force, tangent, damping = _element(coords, state, moduli, viscosity)
    check(result.strain[0, 0], strain)
    check(result.face_force[0, 0].ravel(), force)
    check(result.tangent[0, 0], tangent)
    check(result.damping[0, 0], damping)

    def shifted(scale):
        return _element(coords, state + scale * direction, moduli, viscosity)[1]

    negative_derivative = (shifted(2) - 8 * shifted(1) + 8 * shifted(-1) - shifted(-2)) / 12
    check(result.tangent[0, 0] @ speed.ravel(), negative_derivative)


@pytest.mark.parametrize('stretch, drag', [(1, 0), (1.5, 0), (1, 2), (1.5, 2)])
def test_single_stretch(dtype, check, stretch, drag):
    points = np.array([[[0, 0, 0], [stretch, 0, 0], [0, 1, 0]]], dtype=dtype)
    speed = np.zeros_like(points)
    speed[0, 1, 0] = 0.5
    result = cloth_membrane_implicit(UV[:3].astype(dtype), points, speed, FACE, [0, 1, 0], np.zeros_like(points),
                                     0.25, 4, 1, 0, drag, fixed=[True, False, True], iterations=1)
    strain = (stretch**2 - 1) / 2
    tension = 2 * stretch * strain
    coefficient = 0.25**2 * 2 * (stretch**2 + strain) + 0.25 * drag * stretch**2 / 2
    updated = 0.5 - (0.25 * tension + coefficient * 0.5) / (1 + 2 * coefficient)
    check(result.velocity[0, 1], [updated, 0, 0])
    check(result.reaction[0, 0], [-tension - coefficient * updated / 0.25, 0, 0])
    np.testing.assert_array_equal(result.position[:, [0, 2]], points[:, [0, 2]])


def test_no_free_nodes(dtype, check):
    points = np.eye(3, dtype=dtype)[None]
    target = np.array([0.25, 0.5, -0.5], dtype=dtype)
    result = cloth_membrane_implicit(UV[:3].astype(dtype), points, points, FACE, [0, 1, 2], points, 0.25,
                                     2, 3, 4, 1, 2, fixed=True, target_velocity=target)
    np.testing.assert_array_equal(result.velocity, np.broadcast_to(target, points.shape))
    np.testing.assert_array_equal(result.position, points + 0.25 * target)
    force = _element(UV[:3], points[0], [2, 3, 4], [1, 1, 2])[1].reshape(points.shape)
    check(result.reaction, np.arange(3)[:, None] * (target - points) / 0.25 - points - force)


def test_mask_degeneracy_and_collapse(dtype):
    uv = np.tile(UV[:3].astype(dtype), (4, 1, 1))
    uv[0, 1] = 0
    uv[1, 2] = [1, np.finfo(dtype).eps]
    points = np.zeros((1, 3, 3), dtype=dtype)
    result = cloth_membrane_implicit(uv, points, points, np.tile(FACE, (4, 1)), 1, points, 0.125,
                                     [np.nan, -1, np.inf, 2], 1, 3, 1, 2, active=[True, True, False, True])
    np.testing.assert_array_equal(result.valid, [[False, False, False, True]])
    for field in result[1:5]:
        np.testing.assert_array_equal(field[:, :3], 0)
    np.testing.assert_array_equal(result.strain[0, 3], [-0.5, -0.5, 0])
    assert result.tangent[0, 3, 3, 3] == -0.5
    for field in result[4:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('nodes', [0, 2])
def test_no_faces(dtype, nodes):
    points = np.ones((1, nodes, 3), dtype=dtype)
    result = cloth_membrane_implicit(np.zeros((nodes, 2), dtype=dtype), points, points, np.empty((0, 3), int),
                                     2, points, 0.25, 1, 2, 3)
    np.testing.assert_array_equal(result.velocity, points * 1.125)
    np.testing.assert_array_equal(result.position, points * 1.28125)
    assert result.tangent.shape == (1, 0, 9, 9)


@pytest.mark.parametrize('change, error', [({'mass': 0}, ValueError), ({'dt': 0}, ValueError),
                                           ({'iterations': -1}, ValueError), ({'active': 1}, TypeError),
                                           ({'warp': -1}, ValueError), ({'faces': FACE - 1}, IndexError)])
def test_invalid(dtype, change, error):
    points = np.eye(3, dtype=dtype)[None]
    params = dict(faces=FACE, mass=1, external_force=points, dt=0.1, warp=1, weft=2, shear=3)
    with pytest.raises(error):
        cloth_membrane_implicit(UV[:3].astype(dtype), points, points, **(params | change))


KERNEL_UV = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
FACES = np.array([[0, 1, 2], [1, 2, 3]])
CASES = [('shared', 129, 8), ('initial', 1, 0), ('moving', 7, 1), ('degenerate', 3, 2),
         ('collapsed', 5, 3), ('axes', 7, 4), ('disabled', 9, 4), ('damping', 5, 6), ('empty', 1, 2)]


def _case(name, count):
    rng = np.random.default_rng(131 + count)
    faces = FACES.copy()
    uv = KERNEL_UV[faces]
    uv[1] = uv[1] @ [[0.75, -0.5], [0.5, 0.75]]
    shape = (count, 4, 3)
    points = (np.pad(KERNEL_UV, ((0, 0), (0, 1))) + rng.uniform(-0.12, 0.12, shape)).astype('f')
    speeds, load, target = rng.uniform(-0.4, 0.4, (3, *shape)).astype('f')
    mass = rng.uniform(0.7, 1.6, shape[:2]).astype('f')
    fixed = np.zeros_like(mass, bool)
    fixed[:, 0] = True
    fixed[1::3, 2] = True
    mass[::2, 0] = 0
    active = np.ones((count, 2), bool)
    active[2::4, 1] = False
    material = rng.uniform(0.2, 2, (5, count, 2)).astype('f')
    if name == 'initial':
        uv = KERNEL_UV
    elif name == 'moving':
        fixed[:] = True
    elif name == 'degenerate':
        uv[0, 2] = uv[0, 1]
        uv[1] = [[0, 0], [1, 0], [2, 0]]
    elif name == 'collapsed':
        points[:, :3] = points[:, :1]
    elif name == 'axes':
        material[:3] = np.array([2., 0.5, 1.25])[:, None, None]
        active[:] = True
    elif name == 'disabled':
        active[:, 1] = False
        material[:, :, 1] = np.nan
    elif name == 'damping':
        material[:3] = 0
        fixed[:] = False
        mass[:, 0] = 1
    elif name == 'empty':
        faces, uv, active, material = faces[:0], KERNEL_UV, active[:, :0], material[:, :, :0]
    return dict(reference=uv, position=points, velocity=speeds, faces=faces, mass=mass, external_force=load,
                dt=0.125, warp=material[0], weft=material[1], shear=material[2], stretch_damping=material[3],
                shear_damping=material[4], fixed=fixed, target_velocity=target, active=active)


def _check(result, inputs, rounds):
    expected = numpy_ref(**inputs, iterations=rounds)
    np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
    fixed = inputs['fixed']
    np.testing.assert_array_equal(result.velocity[fixed], inputs['target_velocity'][fixed])
    np.testing.assert_array_equal(result.position[fixed], expected.position[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    if not rounds:
        np.testing.assert_array_equal(result.velocity[~fixed], inputs['velocity'][~fixed])
    for field in result[1:5]:
        np.testing.assert_array_equal(field[~expected.valid], 0)
    ratios = {}
    for name in expected._fields[1:]:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        diff = np.abs(actual.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float)))
        ratios[name] = float(np.max(diff / bound, initial=0))
        assert ratios[name] <= 1, (name, ratios[name], diff.max())


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,count,rounds', CASES)
def test_step(level, name, count, rounds, tmp_path):
    from neuron_sim.cloth.core.cloth_membrane_implicit import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(name, count)
    program = kernel.build(inputs['faces'], inputs['position'].shape[1], rounds)
    assert program.sbuf_peak <= 212984
    folders = counter()

    def compiled(*args):
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        folder = tmp_path / str(next(folders))
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    def run():
        if level == 'nki':
            with simulator_only():
                result = kernel._run(program, kernel._prepare(**inputs), program.simulate_batch)
        else:
            result = kernel._run(program, kernel._prepare(**inputs), compiled)
        _check(result, inputs, rounds)
        return result

    before = run()
    if name == 'axes':
        inputs['reference'] = inputs['reference'] @ np.array([[0, -1], [1, 0]], np.float32)
        after = run()
        assert np.max(np.abs(before.tangent - after.tangent)) > 0.1
        assert np.max(np.abs(before.velocity - after.velocity)) > 1e-4
    elif name == 'disabled':
        inputs['reference'][1] = np.nan
        inputs['warp'][:, 1] = 1e6
        after = run()
        for old, new in zip(before, after, strict=True):
            np.testing.assert_array_equal(old, new)
    elif name == 'collapsed':
        assert np.any(before.tangent[:, 0])
        np.testing.assert_array_equal(before.face_force[:, 0], 0)


@pytest.mark.simulator
def test_nki_single_face():
    from neuron_sim.cloth.core.cloth_membrane_implicit import kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case('initial', 7)
    inputs['faces'] = FACES[:1]
    for name in ('warp', 'weft', 'shear', 'stretch_damping', 'shear_damping', 'active'):
        inputs[name] = inputs[name][:, :1]
    with simulator_only():
        result = kernel.cloth_membrane_implicit(**inputs, G=2)
    _check(result, inputs, 8)
