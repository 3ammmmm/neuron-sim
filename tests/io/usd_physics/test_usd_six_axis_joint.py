"""Hand-computed D6 tables for the static USDA reader."""

from math import inf, pi

import pytest

from neuron_sim.io.usd_physics.usd_six_axis_joint import parse_usd_six_axis_joints

HEADER = '#usda 1.0\n'
NAMES = ('transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ')


def joint(body='', metadata='', stage='(metersPerUnit = 1)'):
    result, = parse_usd_six_axis_joints(f'{HEADER}{stage} def PhysicsJoint "J" {metadata} {{ {body} }}')
    return result


def limits(record):
    return [(row.axis, row.mode, row.low, row.high, row.low_valid, row.high_valid) for row in record.axes]


def drives(record):
    table = []
    for row in record.axes:
        drive = row.drive
        table.append((row.axis, drive.valid, drive.type, drive.target_position, drive.target_velocity,
                      drive.stiffness, drive.damping, drive.max_force))
    return table


def test_all_free_defaults():
    record = joint()
    assert (record.name, record.path, record.enabled, record.body0, record.body1) == ('J', '/J', True, None, None)
    assert limits(record) == [(name, 'free', -inf, inf, False, False) for name in NAMES]
    assert drives(record) == [(name, False, 'force', 0, 0, 0, 0, inf) for name in NAMES]
    assert all(not row.limit_declared and not row.drive.authored for row in record.axes)


def test_all_locked():
    record = joint('''
        float limit:rotZ:physics:high = -90
        float limit:transZ:physics:low = 3
        float limit:transY:physics:high = 0
        float limit:rotY:physics:low = -45
        float limit:transX:physics:low = 1
        float limit:rotX:physics:high = 0
        float limit:rotZ:physics:low = 180
        float limit:transZ:physics:high = 3
        float limit:transY:physics:low = 0
        float limit:rotY:physics:high = -45
        float limit:transX:physics:high = -1
        float limit:rotX:physics:low = 90
        float drive:rotX:physics:targetPosition = 45
    ''')
    assert limits(record) == [
        ('transX', 'locked', 1, -1, True, True),
        ('transY', 'locked', 0, 0, True, True),
        ('transZ', 'locked', 3, 3, True, True),
        ('rotX', 'locked', pi/2, 0, True, True),
        ('rotY', 'locked', -pi/4, -pi/4, True, True),
        ('rotZ', 'locked', pi, -pi/2, True, True),
    ]
    assert all(row.limit_declared for row in record.axes)
    assert drives(record)[3] == ('rotX', True, 'force', pi/4, 0, 0, 0, inf)


def test_mixed_limits():
    record = joint('''
        float limit:rotZ:physics:high = 720
        float limit:rotY:physics:low = -180
        float limit:transY:physics:high = -2.5e1;
        float limit:transX:physics:low = 0
        float limit:rotZ:physics:low = -90
        float limit:rotX:physics:high = 45
        float limit:transZ:physics:low = -.5
        float limit:transZ:physics:high = +2
        float limit:rotX:physics:low = 45
        float limit:rotY:physics:high = inf
    ''', stage='(metersPerUnit = .5)')
    assert limits(record) == [
        ('transX', 'lower', 0, inf, True, False),
        ('transY', 'upper', -inf, -12.5, False, True),
        ('transZ', 'limited', -.25, 1, True, True),
        ('rotX', 'locked', pi/4, pi/4, True, True),
        ('rotY', 'lower', -pi, inf, True, False),
        ('rotZ', 'limited', -pi/2, 4*pi, True, True),
    ]


def test_drive_table():
    record = joint('''
        float drive:rotY:physics:targetVelocity = -360
        float drive:rotZ:physics:targetPosition = -45
        float drive:transZ:physics:targetVelocity = 9
        float drive:rotX:physics:targetPosition = 180
        float drive:transX:physics:targetPosition = -4
        float drive:transY:physics:targetPosition = 2
        float drive:rotY:physics:targetPosition = 90
        float drive:rotX:physics:targetVelocity = 45
        float drive:transX:physics:targetVelocity = -2
        float drive:transX:physics:stiffness = 3
        float drive:transY:physics:damping = 7
        float drive:transZ:physics:maxForce = 8
        float drive:rotX:physics:maxForce = 12
        float drive:rotX:physics:stiffness = 1
        float drive:rotX:physics:damping = 2
        float drive:rotY:physics:damping = 3
        float drive:rotY:physics:stiffness = 4
        uniform token drive:rotY:physics:type = "acceleration"
        token drive:transY:physics:type = "force"
        float drive:rotZ:physics:maxForce = 0
    ''', stage='(kilogramsPerUnit = 2; metersPerUnit = .5)')
    assert drives(record) == [
        ('transX', True, 'force', -2, -1, 6, 0, inf),
        ('transY', True, 'force', 1, 0, 0, 14, inf),
        ('transZ', True, 'force', 0, 4.5, 0, 0, 8),
        ('rotX', True, 'force', pi, pi/4, 90/pi, 180/pi, 6),
        ('rotY', True, 'acceleration', pi/2, -2*pi, 4, 3, inf),
        ('rotZ', True, 'force', -pi/4, 0, 0, 0, 0),
    ]
    assert record.axes[5].drive.authored == {'targetPosition', 'maxForce'}
    assert limits(record) == [(name, 'free', -inf, inf, False, False) for name in NAMES]


@pytest.mark.parametrize('op', ['', 'prepend', 'append'])
def test_schema_defaults_and_explicit_zero(op):
    record = joint('''
        float limit:transY:physics:low = -inf
        float drive:rotZ:physics:targetVelocity = 0
        float drive:rotZ:physics:maxForce = inf
    ''', f'''({op} apiSchemas = ["PhysicsDriveAPI:rotZ", "PhysicsLimitAPI:transY",
                                "PhysicsDriveAPI:transX", "PhysicsLimitAPI:rotX",])''')
    assert [row.limit_declared for row in record.axes] == [False, True, False, True, False, False]
    assert [row.drive.valid for row in record.axes] == [True, False, False, False, False, True]
    assert not record.axes[0].drive.authored
    assert record.axes[5].drive.authored == {'targetVelocity', 'maxForce'}
    assert limits(record) == [(name, 'free', -inf, inf, False, False) for name in NAMES]


def test_paths_scope_default_centimeters_and_comments():
    first, second = parse_usd_six_axis_joints(HEADER + '''
        def Xform "Root" {
            def Mesh "M" {
                point3f[] points = [(0,0,0),(0,1,0),(1,0,0)]
                int[] faceVertexCounts = [3] int[] faceVertexIndices = [0,1,2]
            }
            def PhysicsJoint "J" {
                rel physics:body1 = </Root/M>
                bool physics:jointEnabled = false
                # float limit:transX:physics:low = 5 }
                float limit:transX:physics:low = 150
                float drive:transX:physics:maxForce = 200
                rel physics:body0 = </Base>
            }
        }
        def Scope "Right" { def PhysicsJoint "J" {
            // float drive:transX:physics:maxForce = 120
            float limit:transX:physics:low = -25
        } }
    ''')
    assert (first.path, second.path) == ('/Root/J', '/Right/J')
    assert (first.body0, first.body1, first.enabled) == ('/Base', '/Root/M', False)
    assert (second.body0, second.body1, second.enabled) == (None, None, True)
    assert (first.axes[0].low, second.axes[0].low) == (1.5, -.25)
    assert first.axes[0].drive.max_force == 2
    assert not second.axes[0].drive.valid


@pytest.mark.parametrize(('key', 'dtype', 'first', 'second'), [
    ('limit:rotY:physics:low', 'float', '1', '2'),
    ('limit:transX:physics:high', 'float', '0', '0'),
    ('drive:rotZ:physics:stiffness', 'float', '0', '7'),
    ('drive:transY:physics:type', 'token', '"force"', '"acceleration"'),
    ('physics:body1', 'rel', '</A>', '</B>'),
])
def test_duplicate_property(key, dtype, first, second):
    with pytest.raises(ValueError, match=f'/J: {key}: duplicate'):
        joint(f'{dtype} {key} = {first}; float drive:rotX:physics:damping = 5; {dtype} {key} = {second}')


@pytest.mark.parametrize('schema', ['PhysicsLimitAPI:rotX', 'PhysicsDriveAPI:transZ'])
def test_duplicate_schema(schema):
    with pytest.raises(ValueError, match=f'/J: duplicate schema.*{schema}'):
        joint(metadata=f'(prepend apiSchemas = ["{schema}", "{schema}"])')


@pytest.mark.parametrize(('body', 'message'), [
    ('float limit:rotW:physics:low = 1', 'rotW'),
    ('float drive:linear:physics:damping = 1', 'linear'),
    ('float drive:rotX:physics:low = 1', 'low'),
    ('float limit:rotY:other:high = 1', 'other'),
    ('int limit:transY:physics:high = 2', 'invalid type'),
    ('token drive:rotZ:physics:type = "torque"', 'invalid drive type'),
    ('float drive:transX:physics:damping = -1', 'negative'),
    ('float drive:rotY:physics:stiffness = -1', 'negative'),
    ('float drive:rotX:physics:maxForce = -1', 'negative'),
    ('float drive:transZ:physics:targetVelocity = inf', 'invalid number'),
    ('float limit:rotX:physics:high = nan', 'invalid number'),
    ('float limit:rotY:physics:low = 1e999', 'invalid number'),
    ('float limit:transZ:physics:low = 1.2.3', 'invalid number'),
])
def test_invalid_property(body, message):
    with pytest.raises(ValueError, match=f'/J:.*{message}'):
        joint(body)


@pytest.mark.parametrize(('source', 'message'), [
    ('(metersPerUnit = 0)', 'positive'),
    ('(kilogramsPerUnit = -1)', 'positive'),
    ('(metersPerUnit = 1e-200) def PhysicsJoint "J" {}', 'invalid unit scale'),
    ('(metersPerUnit = 1e200) def PhysicsJoint "J" {}', 'invalid unit scale'),
    ('(metersPerUnit = 1 metersPerUnit = 2)', 'duplicate metersPerUnit'),
    ('def PhysicsJoint "J" (apiSchemas = ["PhysicsDriveAPI:rx"]) {}', 'invalid axis schema'),
    ('def PhysicsJoint "J" {} def PhysicsJoint "J" {}', 'duplicate prim: /J'),
    ('def PhysicsJoint "J" { float limit:rotZ:physics:low = -90', 'end of input'),
])
def test_malformed_stage(source, message):
    with pytest.raises(ValueError, match=message):
        parse_usd_six_axis_joints(HEADER + source)


def test_text_boundary():
    assert parse_usd_six_axis_joints(HEADER + 'def Scope "Empty" {}') == []
    with pytest.raises(ValueError, match='header'):
        parse_usd_six_axis_joints('def PhysicsJoint "J" {}')
    with pytest.raises(NotImplementedError, match='binary'):
        parse_usd_six_axis_joints(b'PXR-USDC')
    with pytest.raises(NotImplementedError, match='animation'):
        joint('float drive:transX:physics:targetVelocity.timeSamples = {1: 0}')
    with pytest.raises(NotImplementedError, match='composition'):
        joint(metadata='(references = @other.usda@)')
