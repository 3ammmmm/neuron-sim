"""Independent examples for static USD physics scene loading."""

import pytest

from neuron_sim.io.usd_physics.usd_physics_scene import parse_usd_physics_scene

HEADER = '#usda 1.0\n'


def test_unauthored_defaults():
    stage = parse_usd_physics_scene(HEADER + 'def PhysicsScene "Earth" {}', 'earth.usda')
    assert stage.source == 'earth.usda'
    assert stage.up_axis == 'Y'
    assert stage.meters_per_unit == 0.01
    assert stage.time_codes_per_second == 24
    assert stage.seconds_per_time_code == 1 / 24
    scene, = stage.scenes
    assert scene.path == '/Earth'
    assert scene.authored_direction is None and scene.authored_magnitude is None
    assert scene.gravity_direction == (0, 0, -1)
    assert scene.gravity_magnitude == 9.81
    assert scene.gravity == (0, 0, -9.81)
    assert scene.timestep is None


@pytest.mark.parametrize(('scale', 'magnitude'), [('1', '10'), ('.01', '1000'), ('1e-3', '10000'), ('2.5', '4')])
def test_length_conversion(scale, magnitude):
    stage = parse_usd_physics_scene(HEADER + f'''
        (metersPerUnit = {scale}; upAxis = "Z"; timeCodesPerSecond = 100)
        def PhysicsScene "Slope" {{
            uniform vector3f physics:gravityDirection = (0, 3, -4)
            float physics:gravityMagnitude = {magnitude}
        }}''')
    scene, = stage.scenes
    assert stage.up_axis == 'Z'
    assert scene.authored_direction == (0, 3, -4)
    assert scene.authored_magnitude == float(magnitude)
    assert scene.gravity_direction == (0, .6, -.8)
    assert scene.gravity_magnitude == 10
    assert scene.gravity == (0, 6, -8)
    assert scene.timestep is None


def test_y_up_rotation_and_time_units():
    stage = parse_usd_physics_scene(HEADER + '''
        (upAxis = "Y"; metersPerUnit = 0.5; framesPerSecond = 25; timeCodesPerSecond = 50)
        def PhysicsScene "Tilt" {
            vector3f physics:gravityDirection = (2, -3, 6)
            float physics:gravityMagnitude = 14
            int physxScene:timeStepsPerSecond = 200
        }''')
    scene, = stage.scenes
    assert scene.gravity == (2, -6, -3)
    assert scene.timestep == .005
    assert stage.seconds_per_time_code == .02
    assert stage.time_codes_per_second == 50


def test_zero_and_missing_are_distinct():
    stage = parse_usd_physics_scene(HEADER + '''
        (metersPerUnit = 10; framesPerSecond = 40; upAxis = "Z")
        def PhysicsScene "Space" { float physics:gravityMagnitude = 0 }
        def PhysicsScene "Side" { vector3f physics:gravityDirection = (-2, 0, 0) }
    ''')
    space, side = stage.scenes
    assert stage.seconds_per_time_code == .025
    assert space.gravity == (0, 0, 0)
    assert space.gravity_direction == (0, 0, -1)
    assert space.authored_magnitude == space.gravity_magnitude == 0
    assert side.authored_magnitude is None
    assert side.gravity == (-9.81, 0, 0)


def test_nested_forward_owners_and_declaration_order():
    stage = parse_usd_physics_scene(HEADER + '''
        def Xform "World" {
            # def PhysicsScene "Fake" {}
            def Cube "Box" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {
                rel physics:simulationOwner = </World/A/Sim>
            }
            def Sphere "Ball" (apiSchemas = ["PhysicsCollisionAPI"]) { double radius = 2 }
            def Xform "Empty" { rel physics:simulationOwner = [] }
            def Cube "Cleared" { rel physics:simulationOwner = None }
            def Scope "Z" {
                def PhysicsScene "Sim" { int newton:timeStepsPerSecond = 125 }
            }
            def Scope "A" {
                def PhysicsScene "Sim" { float physics:gravityMagnitude = 300 }
                def Mesh "Ball" { rel physics:simulationOwner = [</World/A/Sim>, </World/Z/Sim>] }
            }
        }''')
    first, second = stage.scenes
    assert (first.path, second.path) == ('/World/Z/Sim', '/World/A/Sim')
    assert first.timestep == .008 and second.timestep is None
    assert second.gravity == (0, 0, -3)
    assert stage.owners == {
        '/World/Box': ('/World/A/Sim',),
        '/World/Ball': ('/World/Z/Sim',),
        '/World/Empty': ('/World/Z/Sim',),
        '/World/Cleared': ('/World/Z/Sim',),
        '/World/A/Ball': ('/World/A/Sim', '/World/Z/Sim'),
    }


def test_no_scene_does_not_invent_a_path():
    stage = parse_usd_physics_scene(HEADER + 'def Xform "Body" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}')
    assert stage.scenes == ()
    assert stage.owners == {'/Body': ()}


@pytest.mark.parametrize('target', ['</Missing>', '</World>', '<Sim>', '"/Sim"', '[</Sim>, </Sim>]', '[</Sim>, </X>]'])
def test_bad_owner_reports_referrer(target):
    text = HEADER + f'''
        def PhysicsScene "Sim" {{}}
        def Xform "World" {{ def Cube "Body" {{ rel physics:simulationOwner = {target} }} }}'''
    with pytest.raises(ValueError, match=r'bad.usda: /World/Body: .*simulationOwner'):
        parse_usd_physics_scene(text, 'bad.usda')


@pytest.mark.parametrize('field', [
    'vector3f physics:gravityDirection = (0,0,0)',
    'float physics:gravityMagnitude = 0; vector3f physics:gravityDirection = (0,0,0)',
    'vector3f physics:gravityDirection = (1,2)',
    'vector3f physics:gravityDirection = (1,inf,3)',
    'vector3f physics:gravityDirection = (1,2,NaN)',
    'float physics:gravityMagnitude = -1',
    'float physics:gravityMagnitude = 1e500',
    'float physics:gravityMagnitude = 1; float physics:gravityMagnitude = 2',
    'int physxScene:timeStepsPerSecond = 0',
    'int newton:timeStepsPerSecond = -1',
    'int physics:timeStepsPerSecond = 2.5',
])
def test_invalid_scene_reports_nested_path(field):
    text = HEADER + f'def Scope "Root" {{ def PhysicsScene "Bad" {{ {field} }} }}'
    with pytest.raises(ValueError, match='asset.usda: /Root/Bad:'):
        parse_usd_physics_scene(text, 'asset.usda')


@pytest.mark.parametrize('metadata', [
    'upAxis = "X"', 'metersPerUnit = 0', 'metersPerUnit = -1', 'metersPerUnit = nan',
    'framesPerSecond = 0', 'timeCodesPerSecond = -1', 'timeCodesPerSecond = inf',
])
def test_invalid_stage_units(metadata):
    with pytest.raises(ValueError, match='units.usda: /: ' + metadata.split()[0]):
        parse_usd_physics_scene(HEADER + f'({metadata})', 'units.usda')


def test_duplicate_scene_is_not_overwritten():
    with pytest.raises(ValueError, match='/Main: duplicate prim'):
        parse_usd_physics_scene(HEADER + 'def PhysicsScene "Main" {} def PhysicsScene "Main" {}')


def test_truncated_scene_reports_path():
    with pytest.raises(ValueError, match='cut.usda: /Main: .*end of input'):
        parse_usd_physics_scene(HEADER + 'def PhysicsScene "Main" { float physics:gravityMagnitude =', 'cut.usda')


def test_missing_header_reports_source():
    with pytest.raises(ValueError, match='bad.usda: /: .*#usda'):
        parse_usd_physics_scene('def PhysicsScene "Main" {}', 'bad.usda')


def test_animated_gravity_is_not_silently_defaulted():
    with pytest.raises(NotImplementedError, match='/Main: .*timeSamples'):
        parse_usd_physics_scene(HEADER + 'def PhysicsScene "Main" { float physics:gravityMagnitude.timeSamples = {} }')
