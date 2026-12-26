"""Hand-authored joint declarations and expected raw scene records."""

import math

import pytest

from neuron_sim.io.usd_physics.usda_joint_scene import parse_usda_joint_scene

HEADER = '#usda 1.0\n'


def check_number(actual, expected):
    if expected is None:
        assert actual is None
    elif math.isnan(expected):
        assert math.isnan(actual)
    else:
        assert actual == expected
        assert math.copysign(1, actual) == math.copysign(1, expected)


def check_scene(source, unit_declared, unit, joints):
    scene = parse_usda_joint_scene(HEADER + source)
    assert scene.has_meters_per_unit is unit_declared
    check_number(scene.meters_per_unit, unit)
    assert [joint.path for joint in scene.joints] == [path for path, _ in joints]
    for joint, (_, limits) in zip(scene.joints, joints, strict=True):
        assert [limit.axis for limit in joint.limits] == [record[0] for record in limits]
        for limit, (_, has_low, low, has_high, high) in zip(joint.limits, limits, strict=True):
            assert limit.has_low is has_low
            assert limit.has_high is has_high
            check_number(limit.low, low)
            check_number(limit.high, high)


@pytest.mark.parametrize(('source', 'declared', 'unit', 'joints'), [
    ('', False, None, []),
    ('def Scope "World" {}', False, None, []),
    ('(metersPerUnit = 1) def Scope "World" {}', True, 1, []),
    ('def PhysicsJoint "J" {}', False, None, [('/J', [])]),
    ('(metersPerUnit = 0)', True, 0, []),
    ('(metersPerUnit = .01) def PhysicsJoint "Free" {}', True, .01, [('/Free', [])]),
    ('(defaultPrim="Root"; metersPerUnit=1e-3; upAxis="Z") def Xform "Root" {}', True, .001, []),
    ('# def PhysicsJoint "Ghost" {}\n// metersPerUnit = 42\n', False, None, []),
    ('def PhysicsJoint "Joint_2" (apiSchemas=[]) {}', False, None, [('/Joint_2', [])]),
    ('def PhysicsJoint "Drive" (prepend apiSchemas=["PhysicsDriveAPI:rotX"]) {}', False, None, [('/Drive', [])]),
    ('def Xform "A" { def Scope "B" { def Xform "C" { def PhysicsJoint "J" {} } } }',
     False, None, [('/A/B/C/J', [])]),
])
def test_scene_and_unlimited_joints(source, declared, unit, joints):
    check_scene(source, declared, unit, joints)


@pytest.mark.parametrize(('body', 'expected'), [
    ('', ('rotX', False, None, False, None)),
    ('float limit:rotX:physics:low = 0', ('rotX', True, 0, False, None)),
    ('float limit:rotX:physics:high = -0.0', ('rotX', False, None, True, -0.0)),
    ('float limit:rotX:physics:low = -.125E+2', ('rotX', True, -12.5, False, None)),
    ('uniform float limit:rotX:physics:high = +90.', ('rotX', False, None, True, 90)),
    ('float limit:rotX:physics:high=45; float limit:rotX:physics:low=-90', ('rotX', True, -90, True, 45)),
    ('float limit:rotX:physics:low=-90\nfloat limit:rotX:physics:high=45', ('rotX', True, -90, True, 45)),
    ('float limit:rotX:physics:low=5; float limit:rotX:physics:high=-2', ('rotX', True, 5, True, -2)),
    ('float limit:rotX:physics:low=0; float limit:rotX:physics:high=0', ('rotX', True, 0, True, 0)),
    ('float limit:rotX:physics:low=17; float limit:rotX:physics:high=17', ('rotX', True, 17, True, 17)),
    ('float limit:rotX:physics:low=-inf; float limit:rotX:physics:high=inf',
     ('rotX', True, -math.inf, True, math.inf)),
    ('float limit:rotX:physics:high=-Infinity; float limit:rotX:physics:low=+Infinity',
     ('rotX', True, math.inf, True, -math.inf)),
    ('float limit:rotX:physics:low=nan', ('rotX', True, math.nan, False, None)),
    ('float limit:rotX:physics:high=3.402823466e38', ('rotX', False, None, True, 3.402823466e38)),
    ('# float limit:rotX:physics:low=4 }\nfloat limit:rotX:physics:high=1e-12',
     ('rotX', False, None, True, 1e-12)),
])
def test_raw_bounds(body, expected):
    source = 'def PhysicsJoint "J" (prepend apiSchemas = ["PhysicsLimitAPI:rotX"]) {' + body + '}'
    check_scene(source, False, None, [('/J', [expected])])


def test_six_axes_in_schema_order_not_property_order():
    check_scene('''(metersPerUnit = 0.0254)
        def PhysicsJoint "Mixed" (prepend apiSchemas = [
            "PhysicsLimitAPI:rotZ", "PhysicsLimitAPI:transY", "PhysicsLimitAPI:rotX",
            "PhysicsDriveAPI:transZ", // unrelated instance
            "PhysicsLimitAPI:transX", "PhysicsLimitAPI:rotY", "PhysicsLimitAPI:transZ",
        ]) {
            float limit:transX:physics:high = 12
            float limit:rotY:physics:low = -75
            float limit:transZ:physics:low = 8.125
            float limit:rotZ:physics:high = 120
            float limit:transX:physics:low = -3
            float limit:transY:physics:high = 0
            float limit:transZ:physics:high = -9
            float limit:rotZ:physics:low = -60
        }''', True, .0254, [('/Mixed', [
            ('rotZ', True, -60, True, 120),
            ('transY', False, None, True, 0),
            ('rotX', False, None, False, None),
            ('transX', True, -3, True, 12),
            ('rotY', True, -75, False, None),
            ('transZ', True, 8.125, True, -9),
        ])])


def test_same_name_in_different_scopes():
    check_scene('''def Xform "World" {
        def Scope "Left" {
            def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transX"]) {
                float limit:transX:physics:low = -4
            }
        }
        def Xform "Right" {
            def PhysicsJoint "J" (append apiSchemas=["PhysicsLimitAPI:transX"]) {
                float limit:transX:physics:high = 9
            }
        }
        def PhysicsJoint "J" {}
    }''', False, None, [
        ('/World/Left/J', [('transX', True, -4, False, None)]),
        ('/World/Right/J', [('transX', False, None, True, 9)]),
        ('/World/J', []),
    ])


def test_unlimited_around_empty_instance():
    check_scene('''(metersPerUnit = 100)
        def PhysicsJoint "Z" {}
        def PhysicsJoint "B" (apiSchemas=["PhysicsLimitAPI:distance"]) {}
        def PhysicsJoint "A" {}''', True, 100, [
            ('/Z', []), ('/B', [('distance', False, None, False, None)]), ('/A', []),
        ])


def test_parent_and_child_bounds_do_not_mix():
    check_scene('''def PhysicsJoint "Root" (apiSchemas=["PhysicsLimitAPI:rotY"]) {
        def PhysicsJoint "Child" (apiSchemas=["PhysicsLimitAPI:rotY"]) {
            float limit:rotY:physics:low=4
        }
        float limit:rotY:physics:low=1
    }''', False, None, [
        ('/Root', [('rotY', True, 1, False, None)]),
        ('/Root/Child', [('rotY', True, 4, False, None)]),
    ])


@pytest.mark.parametrize(('source', 'reason'), [
    ('(metersPerUnit=0; metersPerUnit=1)', 'duplicate metersPerUnit'),
    ('def PhysicsJoint "J" {} def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotX"]) {}', 'duplicate prim: /J'),
    ('def Scope "A" {def PhysicsJoint "J" {} def Xform "J" {}}', 'duplicate prim: /A/J'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotX", "PhysicsLimitAPI:rotX"]) {}', 'duplicate.*rotX'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotX"] apiSchemas=[]) {}', 'duplicate apiSchemas'),
    ('def PhysicsJoint "J" {float limit:rotX:physics:low=0}', 'no PhysicsLimitAPI:rotX'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:"]) {}', 'invalid schema'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI"]) {}', 'invalid.*axis'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotY"]) {float limit:rotX:physics:high=0}',
     'no PhysicsLimitAPI:rotX'),
    ('(metersPerUnit="1")', 'numeric'),
    ('def Scope "World" {def PhysicsJoint "J" {}', 'end of input'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotY"', 'end of input'),
])
def test_conflicting_or_malformed_scene(source, reason):
    with pytest.raises(ValueError, match=reason):
        parse_usda_joint_scene(HEADER + source)


@pytest.mark.parametrize(('body', 'reason'), [
    ('float limit:rotZ:physics:low=0; float limit:rotZ:physics:low=-1', 'duplicate.*low'),
    ('float limit:rotZ:physics:high=inf; float limit:rotZ:physics:high=20', 'duplicate.*high'),
    ('float limit:rotZ:physics:low=1e', 'numeric'),
    ('float limit:rotZ:physics:high=', 'numeric'),
    ('float limit:rotZ:physics:lower=1', 'invalid limit'),
])
def test_invalid_bounds(body, reason):
    with pytest.raises(ValueError, match=reason):
        parse_usda_joint_scene(HEADER + 'def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotZ"]) {' + body + '}')


def test_header_required():
    with pytest.raises(ValueError, match='header'):
        parse_usda_joint_scene('def PhysicsJoint "J" {}')
