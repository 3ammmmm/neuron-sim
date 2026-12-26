"""Closed-form wet/dry cycles and virtual work from three side lengths, then the kernel against the reference.

The kernel cases are a two-level replay of reversible hygroscopic membrane loads.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import cloth_hygrostrain
from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import cloth_hygrostrain as numpy_ref
from tests.support import compiled as compiled_support

FACE = np.array([[0, 1, 2]])
UV = np.array([[0, 0], [2, 0], [0, 1]])
MATERIAL = (.5, -.25, 4, 2, 3)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('water', [0, .25, 1, 1.5])
def test_free_swelling(dtype, water):
    along, across = 1 + water/2, 1 - water/4
    points = np.array([[[1, 2, 3], [1, 2 - 2*along, 3], [1, 2, 3 + across]]], dtype)
    result = cloth_hygrostrain(UV.astype(dtype), points, FACE, np.array([[water]], dtype), *MATERIAL)
    assert result.valid.all()
    np.testing.assert_array_equal(result.stretch, [[[along, across]]])
    np.testing.assert_array_equal(result.reference_metric, [[np.diag([4*along**2, across**2])]])
    for field in result[2:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('extension', [1, 1.25])
def test_fixed_edge_cycle(dtype, extension):
    dry = UV[FACE].astype(dtype)
    points = np.array([[[0, 0, 0], [2*extension, 0, 0], [0, 1, 0]]], dtype)
    for water in (0, .5, .5, .25, 1, 0, .5):
        result = cloth_hygrostrain(dry, points, FACE, np.array([[water]], dtype), *MATERIAL, fixed=[True, True, False])
        along, across = 1 + water/2, 1 - water/4
        axial, transverse = (extension**2 - along**2)/2, (1 - across**2)/2
        horizontal, vertical = 2 * extension * axial, 2 * transverse
        force = np.array([[[horizontal, vertical, 0], [-horizontal, 0, 0], [0, -vertical, 0]]])
        np.testing.assert_array_equal(dry, UV[FACE])
        np.testing.assert_array_equal(result.reference_metric, [[np.diag([4*along**2, across**2])]])
        np.testing.assert_array_equal(result.strain, [[np.diag([axial, transverse])]])
        np.testing.assert_array_equal(result.stress, [[np.diag([4*axial, 2*transverse])]])
        np.testing.assert_array_equal(result.energy, [[2*axial**2 + transverse**2]])
        np.testing.assert_array_equal(result.node_force, force)
        np.testing.assert_array_equal(result.reaction, -force * np.array([[1], [1], [0]]))


def _side_energy(dry, points, ratios, stiffness):
    sides = dry[[1, 2, 0]] - dry
    along, across = sides.T
    system = np.column_stack((along**2, across**2, along*across))
    actual = points[..., [1, 2, 0], :] - points
    target = sides * ratios[:, None, :]
    change = np.sum(actual**2, axis=-1) - np.sum(target**2, axis=-1)
    modes = (change/2) @ np.linalg.inv(system).T
    area = abs(np.linalg.det(sides[:2])) / 2
    return area * np.sum(stiffness * modes**2, axis=-1) / 2, modes


def _ratio(actual, expected, terms=None, difference=False):
    tolerance = 16 * np.finfo(np.float32).eps
    if actual.dtype == np.float64:
        tolerance = 32 * np.finfo(float).eps ** (2/3 if difference else 1)
    scale = np.abs(expected) if terms is None else terms
    ratio = np.abs(actual.astype(float) - expected) / (tolerance * (1 + scale))
    assert ratio.max() <= 1, ratio
    return ratio.max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_adjacent_energy_gradient(dtype, count):
    rng = np.random.default_rng(730)
    dry = np.array([[0, 0], [1.2, .2], [-.15, 1], [1.1, 1.3]], dtype)
    faces = np.array([[0, 1, 2], [2, 3, 1]])
    points = (np.pad(dry, ((0, 0), (0, 1))) + rng.uniform(-.16, .16, (count, 4, 3))).astype(dtype)
    water = rng.uniform(0, 1, (count, 2)).astype(dtype)
    water[::3, 0] = 0
    water[1::3, 1] = 0
    fixed = rng.random((count, 4)) < .5
    params = np.array([[.21, -.13], [-.17, .34], [2.2, 1.6], [1.3, 2.5], [.7, .6]], dtype)
    result = cloth_hygrostrain(dry, points, faces, water, *params, fixed=fixed)
    assert all(field.dtype == dtype for field in result[:-1])
    assert result.valid.dtype == np.bool_ and result.valid.shape == water.shape and result.valid.all()
    step = np.cbrt(np.finfo(float).eps)
    offsets = np.eye(9).reshape(9, 1, 3, 3) * step
    assembled = np.zeros(points.shape)
    terms = np.zeros(points.shape)
    ratios = []
    for index, nodes in enumerate(faces):
        base = dry[nodes].astype(float)
        current = points[:, nodes].astype(float)
        coefficients = params[:, index].astype(float)
        stretch = 1 + water[:, index, None].astype(float) * coefficients[:2]
        wet = base * stretch[:, None, :]
        first, second = wet[:, 1] - wet[:, 0], wet[:, 2] - wet[:, 0]
        cross = (np.sum(first**2 + second**2, axis=1) - np.sum((first-second)**2, axis=1))/2
        metric = np.stack((np.sum(first**2, axis=1), cross, cross, np.sum(second**2, axis=1)), axis=1)
        energy, modes = _side_energy(base, current, stretch, coefficients[2:])
        stress = modes * coefficients[2:]
        ratios.extend((
            _ratio(result.stretch[:, index], stretch),
            _ratio(result.reference_metric[:, index], metric.reshape(count, 2, 2)),
            _ratio(result.strain[:, index].reshape(count, 4), modes[:, [0, 2, 2, 1]] * [1, .5, .5, 1]),
            _ratio(result.stress[:, index].reshape(count, 4), stress[:, [0, 2, 2, 1]]),
            _ratio(result.energy[:, index], energy),
        ))
        minus, _ = _side_energy(base, current - offsets, stretch, coefficients[2:])
        plus, _ = _side_energy(base, current + offsets, stretch, coefficients[2:])
        force = ((minus - plus) / (2*step)).T.reshape(current.shape)
        ratios.append(_ratio(result.face_force[:, index], force, difference=True))
        assembled[:, nodes] += force
        terms[:, nodes] += np.abs(force)
    _ratio(result.node_force, assembled, terms, difference=True)
    _ratio(result.reaction, -assembled * fixed[..., None], terms * fixed[..., None], difference=True)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)


def test_invalid_faces_are_local(dtype):
    dry = np.array([UV, UV, UV, UV, UV, UV, UV], dtype)
    dry[1, 1] = 0
    dry[2, 2] = [3, 0]
    dry[3, 0] = np.nan
    points = np.broadcast_to(np.pad(UV, ((0, 0), (0, 1))), (2, 3, 3)).astype(dtype)
    water = np.array([[.5, .5, .5, .5, 4, np.nan, .5], [4, .5, .5, .5, .5, -1, 5]], dtype)
    enabled = np.ones_like(water, dtype=bool)
    enabled[0, -1] = False
    with np.errstate(all='raise'):
        result = cloth_hygrostrain(dry, points, np.tile(FACE, (7, 1)), water, *MATERIAL, enabled=enabled)
    valid = np.zeros_like(enabled)
    valid[0, 0] = valid[1, 4] = True
    np.testing.assert_array_equal(result.valid, valid)
    for field in result[:6]:
        np.testing.assert_array_equal(field[~valid], 0)
    force = [[-9/16, 15/64, 0], [9/16, 0, 0], [0, -15/64, 0]]
    np.testing.assert_array_equal(result.node_force, [force, force])


def test_collapsed_current_is_not_invalid(dtype):
    result = cloth_hygrostrain(UV.astype(dtype), np.zeros((1, 3, 3), dtype), FACE, np.ones((1, 1), dtype), *MATERIAL)
    assert result.valid.all()
    np.testing.assert_array_equal(result.strain, [[np.diag([-9/8, -9/32])]])
    np.testing.assert_array_equal(result.node_force, 0)


def test_empty_mesh(dtype):
    points = np.zeros((7, 3, 3), dtype)
    result = cloth_hygrostrain(UV.astype(dtype), points, FACE[:0], np.empty((7, 0), dtype), *MATERIAL)
    assert result.face_force.shape == (7, 0, 3, 3)
    np.testing.assert_array_equal(result.node_force, points)
    np.testing.assert_array_equal(result.reaction, points)


def _inputs(case, count):
    dry = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)
    faces = np.array([[0, 1, 2], [3, 1, 2]])
    position = np.zeros((count, 4, 3), np.float32)
    position[:, :, :2] = dry
    water = np.full((count, 2), .5, np.float32)
    fixed = np.zeros((count, 4), bool)
    fixed[::2, 1:3] = True
    enabled = np.ones_like(water, bool)
    alpha = np.full_like(water, .25)
    if case == 'free':
        position *= [1.125, .9375, 1.]
    elif case == 'cycle':
        water.fill(0.)
    else:
        position += np.random.default_rng(130).uniform(-.15, .15, position.shape).astype(np.float32)
        water[:, 1] = np.linspace(.1, 1., count, dtype=np.float32)
        alpha[:, 1] = -.375
    if case == 'anisotropic':
        dry = dry[faces]
        dry[1] = dry[1] @ np.array([[1.1, .2], [-.35, .9]], np.float32)
    elif case == 'degenerate':
        dry = dry[faces]
        dry[0, 2] = dry[0, 1]
        position[0] = 0.
        enabled[1, 1] = False
    elif case == 'wet_limit':
        dry = dry[faces]
        dry[0, 2] = np.array([1., 1.], np.float32)
        dry[1, 0, 0] = np.nan
        alpha[::2, 0] = 2.**26
    elif case == 'invalid':
        water[:3, 0] = [np.nan, np.inf, -.125]
        alpha[3:6, 0] = [np.inf, -2., -3.]
        position[6, 0, 2] = np.nan
    elif case == 'tail':
        enabled[::3, 0] = False
        fixed[-1] = True
        water[-1] = [1.25, .875]
    dry.flags.writeable = False
    return dict(reference=dry, position=position, faces=faces, moisture=water, alpha_warp=alpha,
                alpha_weft=-.125, warp=[2.5, 1.75], weft=3., shear=.625, fixed=fixed, enabled=enabled)


def _check(actual, expected, data):
    np.testing.assert_array_equal(actual.valid, expected.valid)
    assert actual.valid.dtype == np.bool_
    terms = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(terms, (slice(None), data['faces']), np.abs(expected.face_force.astype(np.float64)))
    ratios = {}
    for name in expected._fields[:-1]:
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.dtype == np.float32 and value.shape == ref.shape
        scale = terms if name in ('node_force', 'reaction') else np.abs(ref.astype(np.float64))
        error = np.abs(value.astype(np.float64) - ref)
        ratios[name] = float(np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale)), initial=0))
        assert ratios[name] <= 1, (name, ratios[name])
        if name not in ('node_force', 'reaction'):
            np.testing.assert_array_equal(value[~expected.valid], 0.)
    np.testing.assert_array_equal(actual.reaction, np.where(data['fixed'][..., None], -actual.node_force, 0.))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [
    ('free', 1), ('anisotropic', 7), ('cycle', 7), ('shared', 7),
    ('degenerate', 7), ('wet_limit', 7), ('invalid', 7), ('tail', 129),
])
def test_hygrostrain(level, case, count, tmp_path):
    from neuron_sim.cloth.thermal.cloth_hygrostrain import kernel
    from neuron_sim.runtime.conv import Kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs(case, count)
    dry = data['reference'].copy()
    program = kernel.build(data['reference'], data['faces'], 4)
    assert program.writes == kernel.ClothHygrostrain._fields
    launches = 0

    def compiled(program, *args):
        nonlocal launches
        launches += 1
        folder = tmp_path / str(launches)
        folder.mkdir()
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], (0., 1.)).all()
        return outputs

    for frame in range(3 if case == 'cycle' else 1):
        if frame:
            data['moisture'][:] = [.75, .25] if frame == 1 else 0.
        expected = numpy_ref(**data)
        with patch.object(kernel, 'build', return_value=program):
            with simulator_only() if level == 'nki' else patch.object(Kernel, 'simulate_batch', compiled):
                actual = kernel.cloth_hygrostrain(**data)
        np.testing.assert_array_equal(data['reference'], dry)
        _check(actual, expected, data)
        if case == 'free' or (case == 'cycle' and frame != 1):
            np.testing.assert_array_equal(actual.node_force, 0.)
        if case == 'shared':
            assert np.any(actual.reaction) and np.all(actual.valid)
    if level == 'trn2':
        assert launches == (frame + 1) * ((count + 127) // 128)
