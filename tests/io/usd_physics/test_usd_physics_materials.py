"""Hand-authored USDA scenes and expected material tables."""

import pytest

from neuron_sim.io.usd_physics.usd_physics_materials import read_materials

HEADER = '#usda 1.0\n'
TRIANGLE = '''
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    uniform int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [2,0,1]
'''
LIBRARY = '''
def Scope "Looks" {
    def Material "Zinc" (prepend apiSchemas = ["PhysicsMaterialAPI"]) {
        float physics:density = 7.14e3
        float physics:dynamicFriction = .25
        float physics:restitution = 0.125
        float physics:staticFriction = +.625;
    }
    def Material "Unused" {}
    def Material "Ice" { float physics:staticFriction = .0625 }
}
def Material "Ice" { double physics:density = 917 }
'''


def mesh(name='Panel', body=''):
    return f'def Mesh "{name}" {{ {TRIANGLE} {body} }}'


def rows(table):
    return [(row.path, row.static_friction, row.dynamic_friction, row.restitution, row.density)
            for row in table.materials]


@pytest.mark.parametrize('library_first', [False, True])
def test_hierarchy_table(library_first):
    scene = f'''
    def Xform "World" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        def Scope "Left" {{
            {mesh()}
            def Xform "Inner" {{
                {mesh('Direct', 'rel material:binding:physics = </Ice>')}
                {mesh('Inherited')}
            }}
            rel material:binding:physics = </Looks/Ice>
        }}
        def Xform "Right" {{ {mesh()} }}
        rel material:binding:physics = </Looks/Zinc>
        {mesh('Shared', 'rel material:binding:physics = [</Looks/Ice>]')}
    }}
    {mesh()}
    '''
    table = read_materials(HEADER + (LIBRARY + scene if library_first else scene + LIBRARY))
    assert rows(table) == [
        ('/Looks/Zinc', .625, .25, .125, 7140),
        ('/Looks/Unused', 0, 0, 0, 0),
        ('/Looks/Ice', .0625, 0, 0, 0),
        ('/Ice', 0, 0, 0, 917),
    ]
    assert list(table.geom_matid.items()) == [
        ('/World/Left/Panel', 2),
        ('/World/Left/Inner/Direct', 3),
        ('/World/Left/Inner/Inherited', 2),
        ('/World/Right/Panel', 0),
        ('/World/Shared', 2),
        ('/Panel', -1),
    ]
    assert table.diagnostics == ()


@pytest.mark.parametrize(('parent', 'local', 'expected'), [
    ('', '', -1),
    ('rel material:binding = </Ice>', '', 3),
    ('rel material:binding = </Ice>', 'rel material:binding = </Looks/Zinc>', 0),
    ('rel material:binding = </Ice>', 'rel material:binding:physics = </Looks/Ice>', 2),
    ('rel material:binding:physics = </Ice>', 'rel material:binding = </Looks/Zinc>', 3),
    ('', 'rel material:binding:physics = </Looks/Ice> rel material:binding = </Ice>', 2),
])
def test_purpose_and_nested_mesh(parent, local, expected):
    scene = mesh('Outer', parent + mesh('Child', local))
    table = read_materials(HEADER + scene + LIBRARY)
    assert list(table.geom_matid.items()) == [('/Outer', 3 if parent else -1), ('/Outer/Child', expected)]


def test_equal_materials_keep_distinct_ids():
    source = HEADER + 'def Material "Z" {} def Material "A" {}'
    source += mesh('One', 'rel material:binding = </A>') + mesh('Two', 'rel material:binding = </Z>')
    for _ in range(2):
        table = read_materials(source)
        assert table.geom_matid == {'/One': 1, '/Two': 0}
        assert rows(table) == [('/Z', 0, 0, 0, 0), ('/A', 0, 0, 0, 0)]
        with pytest.raises(TypeError):
            table.geom_matid['/One'] = 0


def test_empty_scene():
    table = read_materials(HEADER)
    assert (table.materials, table.geom_matid, table.diagnostics) == ((), {}, ())


def test_diagnostics_do_not_change_values_or_binding():
    scene = '''def Material "M" {
        # float physics:density = 123
        custom token physxMaterial:frictionCombineMode = "max"
        float3[] custom:colors = [(0,1,0),(1,0,0)]
        uniform float physics:restitution = 1
        float physics:dynamicFriction = 1.5 // not limited to one
    }'''
    table = read_materials(HEADER + scene + mesh(body='rel material:binding:preview = </M>'))
    assert table.diagnostics == (
        '/M: unsupported property physxMaterial:frictionCombineMode',
        '/M: unsupported property custom:colors',
        '/Panel: unsupported property material:binding:preview',
    )
    assert rows(table) == [('/M', 0, 1.5, 1, 0)]
    assert table.geom_matid == {'/Panel': -1}


@pytest.mark.parametrize('target', ['/Missing', '/Looks', '/Panel', '/Wrong/Ice'])
def test_missing_or_non_material_target(target):
    panel = mesh(body=f'rel material:binding:physics = <{target}>')
    with pytest.raises(ValueError, match=f'/Panel: missing Material target {target}'):
        read_materials(HEADER + LIBRARY + panel)


def test_invalid_override_never_falls_back():
    panel = mesh(body='rel material:binding = </Missing>')
    with pytest.raises(ValueError, match='/Root/Panel.*Missing'):
        read_materials(HEADER + LIBRARY + f'def Scope "Root" {{ rel material:binding = </Ice> {panel} }}')


@pytest.mark.parametrize(('field', 'value'), [
    ('staticFriction', '-.01'), ('dynamicFriction', '-1'), ('density', '-2e-3'),
    ('restitution', '-0.1'), ('restitution', '1.0001'), ('density', '1e999'),
    ('dynamicFriction', 'nan'), ('staticFriction', '+inf'), ('density', '-inf'),
    ('restitution', '"0.5"'), ('density', '1kg'), ('density', '4e38'),
])
def test_invalid_coefficient(field, value):
    with pytest.raises(ValueError, match=f'/Bad.*physics:{field}'):
        read_materials(HEADER + f'def Material "Bad" {{ float physics:{field} = {value} }}')


@pytest.mark.parametrize('scene', [
    'def Material "M" { int physics:density = 2 }',
    'def Material "M" { float physics:density = 0 float physics:density = 1 }',
    'def Material "M" {} def Scope "M" {}',
    'def Material "M" { float physics:staticFriction = 0',
    'def Material "M" { token physics:unknown = " }',
    'def Material "M" { float[] physics:unknown = [1, 2 }',
    'def Mesh "Empty" {}',
    mesh(body='rel material:binding = </Ice> rel material:binding = </Ice>'),
    mesh(body='rel material:binding = <Ice>'),
    mesh(body='rel material:binding = [</Ice>, </Looks/Ice>]'),
    mesh(body='token material:binding = </Ice>'),
    mesh().replace('[2,0,1]', '[3,0,1]'),
])
def test_malformed_scene(scene):
    with pytest.raises(ValueError):
        read_materials(HEADER + LIBRARY + scene)


@pytest.mark.parametrize('source', [
    b'PXR-USDC', 'PXR-USDC', HEADER + 'def Cube "Box" {}',
    HEADER + mesh().replace('Counts = [3]', 'Counts = [4]'),
    HEADER + 'def Xform "X" { double3 xformOp:translate = (1,2,3) }',
    HEADER + 'def Material "M" { float physics:density.timeSamples = {0:1} }',
    HEADER + 'def Scope "S" (references = @other.usda@) {}',
])
def test_unsupported_usd(source):
    with pytest.raises(NotImplementedError):
        read_materials(source)


def test_header_required():
    with pytest.raises(ValueError, match='usda'):
        read_materials(LIBRARY)
