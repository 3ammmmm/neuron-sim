import pytest

from neuron_sim.io.usd_physics.usd_collision_groups import parse_usda_collision_groups

SHAPES = '''
def Xform "Arm" {
    def Mesh "Tip" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0,1,2]
    }
    def Scope "Hand" {
        def Sphere "Tip" { double radius = 1 }
        def Cube "Pad" {}
    }
}
def Xform "Arm2" { def Capsule "Tip" {} }
def Plane "Floor" {}
'''
LEFT = '''
def PhysicsCollisionGroup "Left" {
    rel collection:colliders:includes = </Arm>
    rel collection:colliders:excludes = </Arm/Hand/Pad>
    rel physics:filteredGroups = </Right>
}
'''
RIGHT = '''
def PhysicsCollisionGroup "Right" {
    rel collection:colliders:includes = [</Floor>, </Arm2>, </Arm/Tip>]
}
'''
PAIRS = (
    ('/Arm/Hand/Tip', '/Arm/Tip'),
    ('/Arm/Hand/Tip', '/Arm2/Tip'),
    ('/Arm/Hand/Tip', '/Floor'),
    ('/Arm/Tip', '/Arm2/Tip'),
    ('/Arm/Tip', '/Floor'),
)


def read(body):
    return parse_usda_collision_groups('#usda 1.0\n' + body)


def test_overlap_and_absolute_identity():
    table = read(SHAPES + LEFT + RIGHT)
    assert table.geom_paths == ('/Arm/Hand/Pad', '/Arm/Hand/Tip', '/Arm/Tip', '/Arm2/Tip', '/Floor')
    assert table.members == {
        '/Left': ('/Arm/Hand/Tip', '/Arm/Tip'),
        '/Right': ('/Arm/Tip', '/Arm2/Tip', '/Floor'),
    }
    assert table.filtered_groups == {'/Left': ('/Right',), '/Right': ()}
    assert table.filtered_pairs == PAIRS


def test_reordered_declarations_and_targets():
    right = RIGHT.replace('</Floor>, </Arm2>, </Arm/Tip>', '</Arm/Tip>, </Floor>, </Arm2>')
    table = read(right + LEFT + SHAPES)
    assert tuple(table.members) == tuple(table.filtered_groups) == ('/Left', '/Right')
    assert table.filtered_pairs == PAIRS
    assert table == read(SHAPES + LEFT + RIGHT)


def test_symmetric_queries():
    table = read(LEFT + RIGHT + SHAPES)
    for first, second in PAIRS:
        assert table.is_filtered(first, second)
        assert table.is_filtered(second, first)
    assert not table.is_filtered('/Floor', '/Arm2/Tip')
    assert not table.is_filtered('/Arm/Tip', '/Arm/Tip')
    assert not table.is_filtered('/Floor', '/Arm/Hand/Pad')
    with pytest.raises(KeyError, match='/Unknown'):
        table.is_filtered('/Floor', '/Unknown')


def test_empty_group():
    table = read(LEFT + SHAPES + 'def PhysicsCollisionGroup "Right" {}')
    assert table.members['/Right'] == ()
    assert table.filtered_pairs == ()


def test_no_groups():
    table = read('def Sphere "Only" {}')
    assert table.geom_paths == ('/Only',)
    assert table.members == table.filtered_groups == {}
    assert table.filtered_pairs == ()


def test_self_filter_and_repeated_targets():
    table = read(SHAPES + '''
        def PhysicsCollisionGroup "Self" {
            rel collection:colliders:includes = [</Arm>, </Arm/Tip>, </Arm>]
            rel physics:filteredGroups = [</Self>, </Self>]
        }
    ''')
    assert table.filtered_pairs == (
        ('/Arm/Hand/Pad', '/Arm/Hand/Tip'),
        ('/Arm/Hand/Pad', '/Arm/Tip'),
        ('/Arm/Hand/Tip', '/Arm/Tip'),
    )


def test_reciprocal_group_filters_are_not_collection_cycles():
    right = RIGHT.replace('}', 'rel physics:filteredGroups = </Left> }')
    assert read(right + LEFT + SHAPES).filtered_pairs == PAIRS


def test_nested_collections_and_shared_dependencies():
    table = read('''
        def PhysicsCollisionGroup "A" {
            rel collection:colliders:excludes = </Sets.collection:cut>
            rel collection:colliders:includes = [</Sets.collection:outer>, </Sets.collection:inner>]
            rel physics:filteredGroups = </B>
        }
        def PhysicsCollisionGroup "B" {
            rel collection:colliders:includes = [</Floor>, </A.collection:colliders>]
        }
        def Scope "Sets" (prepend apiSchemas = ["CollectionAPI:inner", "CollectionAPI:outer"]) {
            rel collection:outer:includes = [</Sets.collection:inner>, </Arm2>]
            rel collection:inner:includes = </Arm>
            rel collection:inner:excludes = </Arm/Hand>
            rel collection:cut:includes = </Arm2/Tip>
        }
    ''' + SHAPES)
    assert table.members == {'/A': ('/Arm/Tip',), '/B': ('/Arm/Tip', '/Floor')}
    assert table.filtered_pairs == (('/Arm/Tip', '/Floor'),)


def test_explicit_only():
    table = read(SHAPES + '''
        def PhysicsCollisionGroup "Explicit" {
            uniform token collection:colliders:expansionRule = "explicitOnly"
            rel collection:colliders:includes = [</Arm>, </Floor>, </Arm/Tip>]
            rel physics:filteredGroups = </Explicit>
        }
    ''')
    assert table.filtered_pairs == (('/Arm/Tip', '/Floor'),)


def test_include_root_and_subtree_exclusion():
    table = read(SHAPES + '''
        def PhysicsCollisionGroup "Rest" {
            uniform bool collection:colliders:includeRoot = true
            rel collection:colliders:excludes = </Arm>
            rel physics:filteredGroups = </Rest>
        }
    ''')
    assert table.filtered_pairs == (('/Arm2/Tip', '/Floor'),)


def test_multiple_filtered_groups():
    table = read(SHAPES + '''
        def Scope "Groups" {
            def PhysicsCollisionGroup "A" {
                rel collection:colliders:includes = </Floor>
                rel physics:filteredGroups = [</Groups/C>, </Groups/B>]
            }
            def PhysicsCollisionGroup "B" { rel collection:colliders:includes = </Arm2> }
            def PhysicsCollisionGroup "C" { rel collection:colliders:includes = </Arm/Tip> }
        }
    ''')
    assert table.filtered_groups['/Groups/A'] == ('/Groups/B', '/Groups/C')
    assert table.filtered_pairs == (('/Arm/Tip', '/Floor'), ('/Arm2/Tip', '/Floor'))


@pytest.mark.parametrize('field', ['includes', 'excludes'])
def test_indirect_cycle_even_if_unused(field):
    with pytest.raises(ValueError, match=r'cycle: .*collection:one'):
        read(f'''def Scope "Sets" {{
            rel collection:one:includes = </Sets.collection:two>
            rel collection:two:{field} = </Sets.collection:one>
        }}''')


def test_direct_cycle():
    with pytest.raises(ValueError, match='cycle: /G.collection:colliders'):
        read('def PhysicsCollisionGroup "G" { rel collection:colliders:includes = </G.collection:colliders> }')


@pytest.mark.parametrize('field', ['includes', 'excludes'])
@pytest.mark.parametrize('target', ['/Arm/Absent', '/Arm.collection:missing'])
def test_dangling_member(field, target):
    with pytest.raises(ValueError, match=f'dangling .*{field} target: {target}'):
        read(SHAPES + f'def PhysicsCollisionGroup "G" {{ rel collection:colliders:{field} = <{target}> }}')


@pytest.mark.parametrize('target', ['/Absent', '/Arm', '/Floor', '/G.collection:colliders'])
def test_invalid_group_target_even_if_empty(target):
    with pytest.raises(ValueError, match=f'invalid filtered group: /G -> {target}'):
        read(SHAPES + f'def PhysicsCollisionGroup "G" {{ rel physics:filteredGroups = <{target}> }}')


@pytest.mark.parametrize(('body', 'message'), [
    ('def Cube "Floor" {}', 'duplicate prim'),
    ('def Scope "S" { rel collection:c:includes = [] rel collection:c:includes = [] }', 'duplicate property'),
    ('def Scope "S" { rel collection:c:includes = <Floor> }', 'absolute target'),
    ('def Scope "S" { rel collection:c:includes = [</Floor>', 'expected ,'),
    ('def Scope "S" { token collection:c:expansionRule = "bad" }', 'invalid expansionRule'),
])
def test_malformed_input(body, message):
    with pytest.raises(ValueError, match=message):
        read(SHAPES + body)
