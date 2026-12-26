from dataclasses import replace
from math import pi

import numpy as np
import pytest

from neuron_sim.io.usd_physics.usd_compound_mass import LocalPose, UsdBody, UsdShape, load_usd_compound_mass

TURN = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
TILT = ((0.6, -0.8, 0), (0.8, 0.6, 0), (0, 0, 1))
BALL = UsdShape('/ball', 'sphere', (1,), mass=1)
BOX = UsdShape('/box', 'box', (2, 4, 6), mass=12)
PAIR = (BALL, UsdShape('/big', 'sphere', (2,), (LocalPose((4, 4, 0)),), mass=3))
PAIR_INERTIA = np.array([[17.2, -12, 0], [-12, 17.2, 0], [0, 0, 29.2]])


def check(actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    value = np.asarray(actual)
    assert value.shape == reference.shape
    error = np.abs(value.astype(np.float64) - reference)
    ratio = error / (16 * np.finfo(value.dtype).eps * (np.abs(reference) + 1))
    assert np.max(ratio) <= 1, (actual, expected, ratio)


def properties(result, mass, center, inertia, dtype=np.float64):
    for value, expected in zip((result.body_mass, result.body_ipos, result.body_inertia),
                               (mass, center, inertia), strict=True):
        assert value.dtype == dtype
        check(value, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('kind', 'dimensions', 'mass', 'specific'), [
    ('sphere', (2,), 32 * pi, (1.6, 1.6, 1.6)),
    ('box', (2, 4, 6), 144, (13 / 3, 10 / 3, 5 / 3)),
    ('cylinder', (2, 6), 72 * pi, (4, 4, 2)),
])
def test_solid(dtype, kind, dimensions, mass, specific):
    shape = UsdShape('/solid', kind, np.array(dimensions, dtype=dtype), density=dtype(3))
    result = load_usd_compound_mass(UsdBody(), [shape], dtype=dtype)
    properties(result, mass, (0, 0, 0), mass * np.diag(specific), dtype)
    assert result.shape_sources == (('/solid', 'shape.density'),)


@pytest.mark.parametrize(('axis', 'expected'), [('X', (4, 8, 8)), ('Y', (8, 4, 8)), ('Z', (8, 8, 4))])
def test_cylinder_axis(axis, expected):
    cylinder = UsdShape('/rod', 'cylinder', (2, 6), axis=axis, mass=2)
    properties(load_usd_compound_mass(UsdBody(), [cylinder]), 2, (0, 0, 0), np.diag(expected))


@pytest.mark.parametrize(('mass', 'density', 'inherited', 'source', 'expected'), [
    (5, 4, 3, 'shape.mass', 5), (0, 4, 3, 'shape.density', 192),
    (None, 0, 3, 'body.density', 144), (None, None, 0, 'material.density', 96),
])
def test_precedence(mass, density, inherited, source, expected):
    shape = replace(BOX, mass=mass, density=density, material_density=2)
    result = load_usd_compound_mass(UsdBody(density=inherited), [shape])
    assert result.shape_sources == (('/box', source),)
    assert result.mass_source == result.center_source == result.inertia_source == 'shapes'
    assert result.body_mass == expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('override', [None, 10])
def test_eccentric_pair(dtype, override):
    result = load_usd_compound_mass(UsdBody(mass=override), PAIR, dtype=dtype)
    properties(result, override or 4, (3, 3, 0), PAIR_INERTIA * (2.5 if override else 1), dtype)
    assert result.mass_source == ('body.mass' if override else 'shapes')
    assert result.shape_sources == (('/ball', 'shape.mass'), ('/big', 'shape.mass'))


def test_mixed_shapes_and_sources():
    ball = replace(BALL, mass=4, poses=(LocalPose((0, 0, 4)),))
    box = replace(BOX, mass=None)
    result = load_usd_compound_mass(UsdBody(density=0.25), [ball, box])
    properties(result, 16, (0, 0, 1), np.diag([101.6, 89.6, 21.6]))
    assert result.shape_sources == (('/ball', 'shape.mass'), ('/box', 'body.density'))


def test_volume_weights_with_only_body_mass():
    result = load_usd_compound_mass(UsdBody(mass=9), [replace(item, mass=None) for item in PAIR])
    properties(result, 9, (32 / 9, 32 / 9, 0),
               13.2 * np.eye(3) + 128 / 9 * np.array([[1, -1, 0], [-1, 1, 0], [0, 0, 2]]))
    assert result.shape_sources == (('/ball', 'volume'), ('/big', 'volume'))


def test_rotated_box():
    box = replace(BOX, poses=(LocalPose(rotation=TILT),))
    properties(load_usd_compound_mass(UsdBody(), [box]), 12, (0, 0, 0),
               [[44.32, 5.76, 0], [5.76, 47.68, 0], [0, 0, 20]])


def test_nested_poses():
    roll = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    poses = (LocalPose((1, 2, 3), TURN), LocalPose((4, 5, 6), roll), LocalPose((1, 2, 3)))
    properties(load_usd_compound_mass(UsdBody(), [replace(BOX, poses=poses)]),
               12, (-1, 7, 11), np.diag([20, 52, 40]))


@pytest.mark.parametrize('rotation', [np.eye(3), np.array(TILT)])
def test_rigid_motion(rotation):
    translation = np.array([11, -3, 8])
    outer = LocalPose(translation, rotation)
    moved = [replace(item, poses=(outer, *item.poses)) for item in reversed(PAIR)]
    result = load_usd_compound_mass(UsdBody(), moved)
    properties(result, 4, translation + rotation @ [3, 3, 0], rotation @ PAIR_INERTIA @ rotation.T)


def test_large_translation_with_fractional_center():
    origin = 1e12
    small = replace(BALL, poses=(LocalPose((origin, 0, 0)),))
    large = replace(BALL, path='/second', mass=2, poses=(LocalPose((origin + 1, 0, 0)),))
    properties(load_usd_compound_mass(UsdBody(), [small, large]), 3, (origin + 2 / 3, 0, 0),
               np.diag([1.2, 1.2 + 2 / 3, 1.2 + 2 / 3]))


def test_authored_center():
    result = load_usd_compound_mass(UsdBody(center_of_mass=(1, 2, 0)), [BALL])
    properties(result, 1, (1, 2, 0), [[4.4, -2, 0], [-2, 1.4, 0], [0, 0, 5.4]])
    assert result.center_source == 'body.center_of_mass'
    assert result.inertia_source == 'shapes'


def test_partial_inertia_override():
    body = UsdBody(mass=20, diagonal_inertia=(2, 3, 4), principal_axes=TILT)
    result = load_usd_compound_mass(body, PAIR)
    properties(result, 20, (3, 3, 0), [[2.64, -0.48, 0], [-0.48, 2.36, 0], [0, 0, 4]])
    assert result.inertia_source == 'body.diagonal_inertia'
    assert result.center_source == 'shapes'


def test_complete_override_without_integration():
    body = UsdBody(mass=5, center_of_mass=(1, 2, 3), diagonal_inertia=(2, 3, 4))
    result = load_usd_compound_mass(body, [UsdShape('/mesh', 'mesh', ())], meters_per_unit=2, kilograms_per_unit=3)
    properties(result, 15, (2, 4, 6), np.diag([24, 36, 48]))
    assert result.shape_sources == ()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stage_units(dtype):
    box = replace(BOX, dimensions=(200, 400, 600), poses=(LocalPose((50, -100, 200)),), mass=None, density=0.25)
    result = load_usd_compound_mass(UsdBody(), [box], meters_per_unit=0.01, kilograms_per_unit=0.001, dtype=dtype)
    properties(result, 12000, (0.5, -1, 2), np.diag([52000, 40000, 20000]), dtype)


@pytest.mark.parametrize(('shape', 'match'), [
    (replace(BALL, dimensions=(0,)), 'dimensions'), (replace(BOX, dimensions=(1, 2, -3)), 'dimensions'),
    (UsdShape('/bad', 'cylinder', (2, 0)), 'dimensions'), (replace(BALL, dimensions=(np.nan,)), 'dimensions'),
    (replace(BOX, dimensions=(1, 2)), 'dimensions'), (replace(BALL, mass=-1), 'mass'),
    (replace(BALL, mass=True), 'mass'), (replace(BALL, density=-1), 'density'),
    (replace(BALL, material_density=np.inf), 'material density'), (replace(BALL, mass=0), 'missing mass'),
    (replace(BALL, poses=(LocalPose(rotation=-np.eye(3)),)), 'rotation'),
    (replace(BALL, poses=(LocalPose(rotation=np.diag([1, 1, 2])),)), 'rotation'),
    (replace(BALL, poses=(LocalPose((1, np.inf, 3)),)), 'translation'),
    (UsdShape('/bad', 'cylinder', (1, 1), axis='W'), 'axis'),
])
def test_bad_shape(shape, match):
    with pytest.raises(ValueError, match=f'{shape.path}.*{match}'):
        load_usd_compound_mass(UsdBody(), [shape])


@pytest.mark.parametrize(('body', 'match'), [
    (UsdBody(mass=np.nan), 'mass'), (UsdBody(density=-2), 'density'),
    (UsdBody(center_of_mass=(1, 2)), 'center'), (UsdBody(diagonal_inertia=(1, 2, 4)), 'inertia'),
    (UsdBody(diagonal_inertia=(0, 1, 1)), 'inertia'), (UsdBody(principal_axes=TURN), 'principal_axes'),
])
def test_bad_body(body, match):
    with pytest.raises(ValueError, match=match):
        load_usd_compound_mass(body, [BALL])


@pytest.mark.parametrize('options', [{'meters_per_unit': 0}, {'kilograms_per_unit': -1}, {'meters_per_unit': np.inf}])
def test_bad_units(options):
    with pytest.raises(ValueError, match='unit'):
        load_usd_compound_mass(UsdBody(), [BOX], **options)


@pytest.mark.parametrize(('options', 'match'), [
    ({'kilograms_per_unit': 1e40}, 'mass'), ({'meters_per_unit': 1e20}, 'inertia'),
    ({'meters_per_unit': 1e-30}, 'inertia'),
])
def test_unrepresentable_float32(options, match):
    with pytest.raises(ValueError, match=match):
        load_usd_compound_mass(UsdBody(), [BALL], dtype=np.float32, **options)


def test_incomplete_geometry():
    with pytest.raises(NotImplementedError, match='/other.*mesh'):
        load_usd_compound_mass(UsdBody(mass=1), [BALL, UsdShape('/other', 'mesh', ())])
    with pytest.raises(ValueError, match='missing shapes'):
        load_usd_compound_mass(UsdBody(mass=1), [])
    with pytest.raises(ValueError, match='/box.*missing mass'):
        load_usd_compound_mass(UsdBody(mass=2), [BALL, replace(BOX, mass=None)])
    with pytest.raises(ValueError, match='duplicate.*ball'):
        load_usd_compound_mass(UsdBody(), [BALL, BALL])
