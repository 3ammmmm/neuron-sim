"""Independent central-inertia and USDA authoring checks."""

import mujoco
import numpy as np
import pytest

from neuron_sim.io.usd_physics.usd_mass_properties import parse_usd_mass_properties

HEADER = '#usda 1.0\n'


def _read(source, length=1, weight=1):
    return parse_usd_mass_properties(HEADER + source, meters_per_unit=length, kilograms_per_unit=weight)


def _one(fields, length=1, weight=1):
    body, = _read(f'def Xform "Body" {{ {fields} }}', length, weight)
    return body


def _check(actual, expected):
    assert actual.dtype == np.float32
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    error = np.abs(actual.astype(np.float64) - reference) / (np.abs(reference) + 1)
    assert np.max(error) <= 16 * np.finfo(np.float32).eps


@pytest.mark.parametrize('length, weight', [(1, 1), (0.25, 8), (2, 0.125), (0.01, 0.001)])
def test_units_and_central_diagonal(length, weight):
    body = _one('''
        float3 physics:diagonalInertia = (5, 3, 4);
        point3f physics:centerOfMass = (-2, .5, +3e1)
        float physics:mass = 12
    ''', length, weight)
    length, weight = float(np.float32(length)), float(np.float32(weight))
    _check(body.mass, 12 * weight)
    _check(body.center_of_mass, np.array([-2, .5, 30]) * length)
    _check(body.diagonal_inertia, np.array([5, 3, 4]) * weight * length**2)
    _check(body.local_inertia, np.array([[5, 0, 0], [0, 3, 0], [0, 0, 4]]) * weight * length**2)
    assert body.principal_axes is None


def test_oblique_principal_frame():
    body = _one('''
        quatf physics:principalAxes = (1, 2, -2, 4)
        float3 physics:diagonalInertia = (3, 4, 5)
        point3f physics:centerOfMass = (9, 6, -2)
        float physics:mass = 7
    ''', 0.5, 8)
    _check(body.principal_axes, [.2, .4, -.4, .8])
    _check(body.diagonal_inertia, [6, 8, 10])
    basis = np.array([[-15, -16, 12], [0, -15, -20], [20, -12, 9]]) / 25
    expected = sum(moment * np.outer(axis, axis) for moment, axis in zip([6, 8, 10], basis.T, strict=True))
    _check(body.local_inertia, expected)
    np.testing.assert_array_equal(body.local_inertia, body.local_inertia.T)


@pytest.mark.parametrize('quat', [(1, 1, 0, 0), (-1, -2, 2, -4), (.125, -.375, .5, .75), (0, 3, 4, -5)])
def test_frame_against_mujoco(quat):
    body = _one(f'float3 physics:diagonalInertia = (2, 5, 6) quatf physics:principalAxes = {quat}')
    unit = np.array(quat, dtype=np.float32).astype(np.float64)
    mujoco.mju_normalize4(unit)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, unit)
    rotation = matrix.reshape(3, 3)
    _check(body.local_inertia, rotation @ np.diag([2, 5, 6]) @ rotation.T)
    assert body.mass is None and body.center_of_mass is None


def test_body_identity_order_and_missing_fields():
    parent, left, right, empty = _read('''
        def Scope "World" {
            def Xform "Left" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) {
                def Cube "Part" { point3f physics:centerOfMass = (0,0,0) }
                float physics:mass = 2 # float physics:mass = 99
            }
            def Xform "Right" {
                def Cube "Part" { quatf physics:principalAxes = (1,0,0,0) }
            }
            def Xform "Empty" (apiSchemas = ["PhysicsMassAPI"]) {}
        }
    ''')
    assert [(body.name, body.path) for body in (parent, left, right, empty)] == [
        ('Left', '/World/Left'), ('Part', '/World/Left/Part'),
        ('Part', '/World/Right/Part'), ('Empty', '/World/Empty')]
    assert parent.mass == 2 and parent.center_of_mass is None
    np.testing.assert_array_equal(left.center_of_mass, [0, 0, 0])
    np.testing.assert_array_equal(right.principal_axes, [1, 0, 0, 0])
    assert left.principal_axes is empty.principal_axes is None
    assert right.center_of_mass is empty.center_of_mass is None
    assert left.mass is right.mass is empty.mass is None
    for body in (parent, left, right, empty):
        assert body.diagonal_inertia is body.local_inertia is None


def test_explicit_zero_is_not_absence_or_density_fallback():
    zero, density = _read('''
        def Sphere "Zero" {
            float physics:density = 12
            float physics:mass = 0
            float3 physics:diagonalInertia = (0,0,0)
        }
        def Sphere "Density" { float physics:density = 9 }
    ''')
    assert zero.mass == 0
    np.testing.assert_array_equal(zero.diagonal_inertia, np.zeros(3))
    np.testing.assert_array_equal(zero.local_inertia, np.zeros((3, 3)))
    assert density.mass is density.diagonal_inertia is density.local_inertia is None


@pytest.mark.parametrize('moments', [(0, 0, 0), (2, 0, 2), (5, 3, 2)])
def test_point_line_plane(moments):
    body = _one(f'float physics:mass = 1 float3 physics:diagonalInertia = {moments}')
    np.testing.assert_array_equal(body.local_inertia, np.diag(moments))


@pytest.mark.parametrize('fields', [
    'float physics:mass = -1', 'float physics:mass = nan', 'float physics:mass = 1e42',
    'float physics:mass = -1e-99', 'float physics:mass = None', 'float physics:mass = (1)',
    'float physics:mass = 0 float3 physics:diagonalInertia = (1,1,1)',
    'float physics:mass = 1 float physics:mass = 2', 'int physics:mass = 1',
    'point3f physics:centerOfMass = (0, inf, 2)', 'point3f physics:centerOfMass = (0, 2)',
    'float3 physics:diagonalInertia = (-1,2,2)', 'float3 physics:diagonalInertia = (1,2,4)',
    'float3 physics:diagonalInertia = (5,2,2)', 'float3 physics:diagonalInertia = (0,3,2)',
    'float3 physics:diagonalInertia = (1,1,NaN)', 'float3 physics:diagonalInertia = (1,1,1,1)',
    'quatf physics:principalAxes = (0,0,0,0)', 'quatf physics:principalAxes = (1,0,0,-inf)',
    'quatf physics:principalAxes = (1,0,0)', 'float physics:density = -2',
])
def test_invalid_record_rejects_whole_input(fields):
    with pytest.raises(ValueError):
        _read('def Xform "Good" { float physics:mass = 1 } def Xform "Bad" {' + fields + '}')


@pytest.mark.parametrize('unit', [0, -1, np.inf, np.nan, True, '1', 1e-55])
def test_invalid_units_even_without_fields(unit):
    with pytest.raises(ValueError):
        _read('', length=unit)
    with pytest.raises(ValueError):
        _read('', weight=unit)


@pytest.mark.parametrize('fields', [
    'float physics:mass = 1e30', 'point3f physics:centerOfMass = (0,1e30,0)',
    'float3 physics:diagonalInertia = (1e20,1e20,1e20)',
])
def test_unrepresentable_si(fields):
    with pytest.raises(ValueError, match='unrepresentable'):
        _one(fields, 1e10, 1e10)


def test_extreme_scale_with_representable_si_moments():
    body = _one('float3 physics:diagonalInertia = (0, 1e-10, 1e-10)', length=1e20)
    moment = float(np.float32(1e-10)) * float(np.float32(1e20))**2
    _check(body.local_inertia, np.diag([0, moment, moment]))


def test_duplicate_identity_and_truncation():
    with pytest.raises(ValueError, match='duplicate prim'):
        _read('def Xform "A" {} def Cube "A" { float physics:mass = 1 }')
    with pytest.raises(ValueError):
        _read('def Xform "A" { float physics:mass = 1')
    with pytest.raises(NotImplementedError):
        _one('float physics:mass.timeSamples = {0: 1}')
