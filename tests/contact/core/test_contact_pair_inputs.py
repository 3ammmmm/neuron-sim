"""Independent, declaration-based checks of narrowphase gather rows."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.contact.core.contact_pair_inputs import make_contact_pair_inputs


def _model(world, extra=''):
    return mujoco.MjModel.from_xml_string(f'<mujoco>{extra}<worldbody>{world}</worldbody></mujoco>')


def _check(source, actual, expected):
    assert tuple(actual) == tuple(expected)
    hit = start = 0
    for family, pairs in expected.items():
        for row, (left, right, width) in zip(actual[family], pairs, strict=True):
            first, second = source.geom(left).id, source.geom(right).id
            assert row.pair_hit == hit, 'pair_hit'
            assert row.slots == slice(start, start + width)
            for side, geom in ((row.first, first), (row.second, second)):
                assert side.geom == geom, 'geometry identity'
                assert side.geom_type == source.geom_type[geom]
                assert side.geom_dataid == source.geom_dataid[geom], 'asset parameter row'
            explicit = [index for index in range(source.npair)
                        if {source.pair_geom1[index], source.pair_geom2[index]} == {first, second}]
            assert row.pair_id == (explicit[0] if explicit else -1)
            original = source.pair_geom1[explicit[0]] if explicit else min(first, second)
            assert row.flipped is bool(first != original)
            hit += 1
            start += width


@pytest.mark.parametrize('family,width', [
    ('plane_sphere', 1), ('plane_capsule', 2), ('plane_ellipsoid', 1), ('plane_cylinder', 4),
    ('plane_convex', 4), ('sphere_sphere', 1), ('sphere_capsule', 1), ('capsule_capsule', 2),
    ('sphere_convex', 1), ('capsule_convex', 2), ('box_box', 8), ('convex_convex', 4),
    ('hfield_sphere', 2), ('hfield_capsule', 2), ('hfield_convex', 4), ('sphere_ellipsoid', 1),
    ('sphere_cylinder', 1), ('capsule_ellipsoid', 1), ('capsule_cylinder', 2),
    ('ellipsoid_ellipsoid', 1), ('ellipsoid_cylinder', 1), ('cylinder_cylinder', 4),
])
def test_family(family, width):
    left, right = family.split('_')
    assets = '''<asset><hfield name="hill" nrow="2" ncol="2" size="1 1 1 .1"/>
                <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/></asset>'''

    def geom(name, kind, size):
        shape = {'convex': 'type="mesh" mesh="tet"', 'hfield': 'type="hfield" hfield="hill"'}
        attributes = shape.get(kind, f'type="{kind}"')
        return f'<geom name="{name}" {attributes} size="{size} .2 .3"/>'

    fixed, moving = geom('left', left, '.11'), geom('right', right, '.17')
    if left not in ('plane', 'hfield') and left != right:
        fixed, moving = moving, fixed
    source = _model(f'{fixed}<body><freejoint/>{moving}</body>', assets)
    model = loader.put_model(source)
    _check(source, make_contact_pair_inputs(model), {family: [('left', 'right', width)]})


def _mixed():
    return _model('''<geom name="floor" type="plane" size="1 1 .1"/>
        <body><freejoint/><geom name="cap" type="capsule" size=".2 .3"/></body>
        <body><freejoint/><geom name="a" size=".1"/></body>
        <body><freejoint/><geom name="b" size=".4"/></body>
        <body><freejoint/><geom name="c" size=".5" contype="0" conaffinity="0"/></body>''',
        '''<contact><pair geom1="cap" geom2="c" margin=".05"/>
        <pair geom1="floor" geom2="b" margin=".02"/></contact>
        <custom><numeric name="max_contact_points" data="1"/></custom>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_sources_and_shared_geoms(dtype):
    source = _mixed()
    model = loader.put_model(source).cast(dtype)
    rows = make_contact_pair_inputs(model)
    _check(source, rows, {'plane_sphere': [('floor', 'b', 1), ('floor', 'a', 1)],
                          'plane_capsule': [('floor', 'cap', 2)], 'sphere_sphere': [('a', 'b', 1)],
                          'sphere_capsule': [('c', 'cap', 1), ('a', 'cap', 1), ('b', 'cap', 1)]})
    specs = layout.table(model)
    for name, shape in [('pair_hit', (7,)), ('broadphase_geom', (7, 2)), ('cand_dist', (8,)), ('contact_dist', (1,))]:
        assert layout.field_shapes(specs[name], model)[0] == shape
    assert make_contact_pair_inputs(model) is rows
    with pytest.raises(TypeError):
        rows['sphere_sphere'] = ()


def test_shared_sphere_across_pair_batches():
    fixed = ''.join(f'<geom name="s{index}" size="{.01 * (index + 1)}"/>' for index in range(129))
    source = _model(f'{fixed}<body><freejoint/><geom name="moving" size="2"/></body>')
    model = loader.put_model(source).cast(np.float32)
    rows = make_contact_pair_inputs(model)
    _check(source, rows, {'sphere_sphere': [(f's{index}', 'moving', 1) for index in range(129)]})
    radii = [(model.geom_size[row.first.geom, 0], model.geom_size[row.second.geom, 0])
             for row in rows['sphere_sphere']]
    expected = [(source.geom(f's{index}').size[0], 2) for index in range(129)]
    np.testing.assert_array_equal(radii, np.asarray(expected, dtype=np.float32))


def test_variable_widths():
    source = _model('''<geom name="hill" type="hfield" hfield="grid"/>
        <body><freejoint/><geom name="small" size=".125"/><geom name="large" size=".625"/></body>''',
        '<asset><hfield name="grid" nrow="11" ncol="11" size="5 5 1 .1"/></asset>')
    _check(source, make_contact_pair_inputs(loader.put_model(source)),
           {'hfield_sphere': [('hill', 'small', 8), ('hill', 'large', 18)]})


@pytest.mark.parametrize('world,extra', [('', ''), ('<geom size=".1"/><geom size=".2"/>', ''),
    ('<geom size=".1"/><body><freejoint/><geom size=".2"/></body>', '<option><flag contact="disable"/></option>')])
def test_empty(world, extra):
    assert make_contact_pair_inputs(loader.put_model(_model(world, extra))) == {}


@pytest.mark.parametrize('fault', ['asset parameter row', 'geometry identity', 'pair_hit'])
def test_reject_corruption(fault):
    source = _model('''<geom name="one" type="mesh" mesh="first"/>
        <body><freejoint/><geom name="two" type="mesh" mesh="second"/></body>''',
        '''<asset><mesh name="first" vertex="0 0 0  1 0 0  0 1 0  0 0 1"/>
        <mesh name="second" vertex="0 0 0  2 0 0  0 1 0  0 0 1"/></asset>''')
    rows = make_contact_pair_inputs(loader.put_model(source))
    expected = {'convex_convex': [('one', 'two', 4)]}
    _check(source, rows, expected)
    row, = rows['convex_convex']
    if fault == 'asset parameter row':
        bad = replace(row, first=replace(row.first, geom_dataid=row.second.geom_dataid),
                      second=replace(row.second, geom_dataid=row.first.geom_dataid))
    elif fault == 'geometry identity':
        bad = replace(row, first=replace(row.first, geom=row.first.geom + 1))
    else:
        bad = replace(row, pair_hit=None)
    with pytest.raises(AssertionError, match=fault):
        _check(source, {'convex_convex': (bad,)}, expected)
