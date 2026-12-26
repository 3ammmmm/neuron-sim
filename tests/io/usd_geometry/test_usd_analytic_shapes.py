"""Closed-form checks for the independent analytic USDA reader."""

import numpy as np
import pytest

from neuron_sim.io.usd_geometry.usd_analytic_shapes import parse_usda_analytic_shapes
from neuron_sim.types import GeomType

HEADER = '#usda 1.0\n'
METRES = HEADER + '(metersPerUnit = 1)\n'


def _support(shape, direction):
    direction = np.asarray(direction, dtype=float)
    center = np.array(shape.geom_pos)
    if shape.geom_type == GeomType.BOX:
        return center + np.sign(direction) * shape.geom_size
    radius, half_height, _ = shape.geom_size
    if shape.axis is not None:
        index = 'XYZ'.index(shape.axis)
        center[index] += np.sign(direction[index]) * half_height
        if shape.geom_type == GeomType.CYLINDER:
            direction = direction.copy()
            direction[index] = 0
    length = np.linalg.norm(direction)
    return center + radius * direction / length if length else center


def _check_geometry(shape, direction, point, lower, upper):
    np.testing.assert_array_equal(_support(shape, direction), point)
    for sign, bound in [(-1, lower), (1, upper)]:
        supports = [_support(shape, normal) for normal in sign * np.eye(3)]
        np.testing.assert_array_equal(np.diag(supports), bound)


@pytest.mark.parametrize('axis,direction,capsule_point,cylinder_point,capsule_extent,cylinder_extent', [
    ('X', (-12, 3, -4), (-36, 3, -4), (-24, 3, -4), (37, 13, 13), (24, 5, 5)),
    ('Y', (3, -12, -4), (3, -36, -4), (3, -24, -4), (13, 37, 13), (5, 24, 5)),
    ('Z', (3, -4, -12), (3, -4, -36), (3, -4, -24), (13, 13, 37), (5, 5, 24)),
])
def test_axial_support_and_bounds(axis, direction, capsule_point, cylinder_point, capsule_extent, cylinder_extent):
    capsule, cylinder = parse_usda_analytic_shapes(HEADER + f'''
        (metersPerUnit = 0.25; upAxis = "Y")
        def Capsule "cap" {{ double radius = 52; double height = 192; uniform token axis = "{axis}" }}
        def Cylinder "cyl" {{ token axis = "{axis}" double height = 192 double radius = 20 }}
    ''')
    assert (capsule.geom_type, capsule.geom_size, capsule.axis) == (GeomType.CAPSULE, (13, 24, 0), axis)
    assert (cylinder.geom_type, cylinder.geom_size, cylinder.axis) == (GeomType.CYLINDER, (5, 24, 0), axis)
    _check_geometry(capsule, direction, capsule_point, np.negative(capsule_extent), capsule_extent)
    _check_geometry(cylinder, direction, cylinder_point, np.negative(cylinder_extent), cylinder_extent)


def test_sphere_and_scaled_cube_support_and_bounds():
    ball, box = parse_usda_analytic_shapes(HEADER + '''
        def Sphere "ball" { double radius = 5e2 }
        def Cube "box" {
            double size = 400
            float3 xformOp:scale = (1, 2, 3)
            double3 xformOp:translate = (-100, 200, 350)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }
    ''')
    assert (ball.geom_type, ball.geom_size, ball.axis) == (GeomType.SPHERE, (5, 0, 0), None)
    assert (box.geom_type, box.geom_size, box.axis) == (GeomType.BOX, (2, 4, 6), None)
    _check_geometry(ball, (-3, 4, 0), (-3, 4, 0), (-5, -5, -5), (5, 5, 5))
    _check_geometry(box, (1, -2, 3), (1, -2, 9.5), (-3, -2, -2.5), (1, 6, 9.5))


@pytest.mark.parametrize('axis,scale,extent', [
    ('X', (3, 2, 2), (9, 4, 4)), ('Y', (2, 3, 2), (4, 9, 4)), ('Z', (2, 2, 3), (4, 4, 9)),
])
def test_cylinder_axial_scale(axis, scale, extent):
    cylinder, = parse_usda_analytic_shapes(METRES + f'''
        def Cylinder "rod" {{
            double radius = 2 double height = 6 token axis = "{axis}"
            float3 xformOp:scale = {scale} uniform token[] xformOpOrder = ["xformOp:scale"]
        }}
    ''')
    assert cylinder.geom_size == (4, 9, 0)
    np.testing.assert_array_equal(np.diag([_support(cylinder, normal) for normal in np.eye(3)]), extent)


def test_millimetre_dimensions_and_body_relative_offset():
    shape, = parse_usda_analytic_shapes(HEADER + '''
        (metersPerUnit = 1e-3)
        def Xform "base" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
            double3 xformOp:translate = (200,0,0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Capsule "part" {
                double radius = 37 double height = 91
                double3 xformOp:translate = (3,-7,11)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }
        }
    ''')
    assert shape.body_path == '/base'
    actual = np.array(shape.geom_size + shape.geom_pos)
    expected = np.array([.037, .0455, 0, .003, -.007, .011])
    np.testing.assert_array_equal(actual, expected)
    error = np.abs(actual.astype(np.float32) - expected)
    assert np.max(error / (np.abs(expected) + 1)) <= 16 * np.finfo(np.float32).eps


def test_ownership_paths_and_collision_are_independent():
    shapes = parse_usda_analytic_shapes(METRES + '''
        def Xform "A" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
            def Scope "parts" {
                def Sphere "same" (apiSchemas = ["PhysicsCollisionAPI"]) {}
                def Cube "off" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
                    bool physics:collisionEnabled = false
                }
            }
            double3 xformOp:translate = (10,20,30)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
        def Xform "B" (apiSchemas = ["PhysicsRigidBodyAPI"]) {
            def Capsule "same" { bool physics:collisionEnabled = true }
        }
        def Cylinder "self" (apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]) {}
        def Sphere "visual" {}
    ''')
    assert [(item.path, item.body_path, item.collision_enabled) for item in shapes] == [
        ('/A/parts/same', '/A', True), ('/A/parts/off', '/A', False), ('/B/same', '/B', True),
        ('/self', '/self', True), ('/visual', None, False),
    ]
    assert all(item.geom_pos == (0, 0, 0) for item in shapes)
    assert [(item.geom_size, item.axis) for item in shapes] == [
        ((1, 0, 0), None), ((1, 1, 1), None), ((.5, .5, 0), 'Z'), ((1, 1, 0), 'Z'), ((1, 0, 0), None),
    ]


def test_parent_scale_and_transform_order_do_not_leak_to_siblings():
    first, second = parse_usda_analytic_shapes(HEADER + '''
        (defaultPrim = "root" metersPerUnit = 5e-1)
        def Xform "root" (apiSchemas = ["PhysicsRigidBodyAPI"]) {
            bool physics:rigidBodyEnabled = 0
            def Sphere "first" {
                float3 xformOp:scale = (3,3,3)
                double3 xformOp:translate = (1,-2,.5)
                uniform token[] xformOpOrder = ["xformOp:scale", "xformOp:translate",]
            }
            def Sphere "second" { # double radius = -1
                double radius = 7 // }
            }
            float3 xformOp:scale = (2,2,2)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }
    ''')
    assert first.body_path is second.body_path is None
    assert (first.geom_pos, first.geom_size) == ((3, -6, 1.5), (3, 0, 0))
    assert (second.geom_pos, second.geom_size) == ((0, 0, 0), (7, 0, 0))


@pytest.mark.parametrize('kind,attribute,field', [
    ('Sphere', 'double radius = -1', 'radius'), ('Cube', 'double size = 0', 'size'),
    ('Capsule', 'double height = -3', 'height'), ('Cylinder', 'double radius = -2', 'radius'),
    ('Sphere', 'double radius = nan', 'radius'), ('Cylinder', 'double height = 1e400', 'height'),
    ('Cube', 'double size = 1e-324', 'size'), ('Capsule', 'token axis = "x"', 'axis'),
    ('Cylinder', 'uniform token axis = "XY"', 'axis'), ('Sphere', 'int radius = 1', 'radius'),
    ('Cube', 'bool physics:collisionEnabled = yes', 'physics:collisionEnabled'),
    ('Sphere', 'double radius = 1 double radius = 2', 'radius'),
    ('Cube', 'float3 xformOp:scale = (1,0,2)', 'scale'),
])
def test_invalid_property_names_prim_and_field(kind, attribute, field):
    with pytest.raises(ValueError, match=f'/Root/bad:.*{field}'):
        parse_usda_analytic_shapes(METRES + f'def Scope "Root" {{ def {kind} "bad" {{ {attribute} }} }}')


@pytest.mark.parametrize('kind,scale', [
    ('Sphere', (1, 2, 1)), ('Capsule', (1, 1, 2)), ('Cylinder', (2, 1, 1)),
])
def test_non_representable_inherited_scale(kind, scale):
    with pytest.raises(NotImplementedError, match=rf'/group/item:.*scale.*{kind}'):
        parse_usda_analytic_shapes(METRES + f'''
            def Xform "group" {{
                float3 xformOp:scale = {scale} uniform token[] xformOpOrder = ["xformOp:scale"]
                def {kind} "item" {{}}
            }}
        ''')


@pytest.mark.parametrize('source,detail', [
    ('def Cone "thing" {}', 'Cone'), ('def Mesh "thing" {}', 'Mesh'),
    ('def Cube "thing" { matrix4d xformOp:transform = ((1,2)) }', 'xformOp:transform'),
    ('def Xform "thing" { float3 xformOp:rotateXYZ = (1,2,3) }', 'xformOp:rotateXYZ'),
    ('def Sphere "thing" { float3 xformOp:scale = (2,2,2) }', 'xformOpOrder'),
    ('def Cube "thing" { uniform token[] xformOpOrder = ["!resetXformStack!"] }', 'xformOpOrder'),
    ('def Sphere "thing" { double radius.timeSamples = {0: 1} }', 'radius.timeSamples'),
    ('def Xform "thing" (apiSchemas = ["PhysicsCollisionAPI"]) {}', 'collision'),
    ('def Scope "thing" (apiSchemas = ["PhysicsRigidBodyAPI"]) {}', 'apiSchemas'),
    ('def Scope "thing" { bool physics:rigidBodyEnabled = true }', 'rigid body'),
])
def test_unsupported_features_are_located(source, detail):
    with pytest.raises(NotImplementedError, match=f'/thing:.*{detail}'):
        parse_usda_analytic_shapes(METRES + source)


@pytest.mark.parametrize('value', ['-1', '0', 'inf', '1e999'])
def test_invalid_units(value):
    with pytest.raises(ValueError, match='metersPerUnit'):
        parse_usda_analytic_shapes(HEADER + f'(metersPerUnit = {value})')


def test_duplicate_path_truncation_and_header():
    with pytest.raises(ValueError, match='/dup'):
        parse_usda_analytic_shapes(METRES + 'def Sphere "dup" {} def Cube "dup" {}')
    with pytest.raises(ValueError, match='/a/b:.*end of input'):
        parse_usda_analytic_shapes(METRES + 'def Xform "a" { def Cube "b" {')
    with pytest.raises(ValueError, match='header'):
        parse_usda_analytic_shapes('def Sphere "ball" {}')
    assert parse_usda_analytic_shapes(HEADER + 'def Scope "empty" {}') == []
