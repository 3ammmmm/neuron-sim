"""Check complete joint tables against hand-written SI ranges."""

from math import inf, isfinite, pi

import numpy as np
import pytest

from neuron_sim.io.usd_physics.usd_dof_limits import usd_dof_limits
from neuron_sim.io.usd_physics.usda_joint_scene import parse_usda_joint_scene

AXES = ('transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ')
FREE = ('free', -inf, inf, False, False)


def read(body, dtype=float):
    return usd_dof_limits(parse_usda_joint_scene('#usda 1.0\n' + body), dtype=dtype)


def check_endpoint(actual, reference, dtype):
    assert type(actual) is dtype
    if dtype is float or not isfinite(reference) or reference == 0:
        assert actual == reference
    else:
        error = abs(float(actual) - reference) / (abs(reference) + 1)
        assert error <= 16 * np.finfo(np.float32).eps


def check(body, expected):
    check_tables(read(body, np.float32), expected, np.float32)
    tables = read(body)
    check_tables(tables, expected, float)
    return tables


def check_tables(tables, expected, dtype):
    assert [table.path for table in tables] == [path for path, _ in expected]
    for table, (_, rows) in zip(tables, expected, strict=True):
        assert tuple(row.axis for row in table.axes) == AXES
        assert table.free_axes == tuple(axis for axis in AXES if rows.get(axis, FREE) == FREE)
        for row in table.axes:
            state, low, high, low_valid, high_valid = rows.get(row.axis, FREE)
            assert (row.state, row.low_valid, row.high_valid) == (state, low_valid, high_valid)
            check_endpoint(row.low, low, dtype)
            check_endpoint(row.high, high, dtype)
            if row.axis in rows:
                assert row.source.axis == row.axis
            else:
                assert row.source is None


def test_float32_rounds_operands_before_scaling():
    tables = read('''(metersPerUnit=3) def PhysicsJoint "J" (
        apiSchemas=["PhysicsLimitAPI:transX", "PhysicsLimitAPI:rotZ"]
    ) {
        float limit:transX:physics:low=16777217
        float limit:rotZ:physics:high=16777217
    }''', np.float32)
    translation, rotation = tables[0].axes[0], tables[0].axes[5]
    assert translation.source.low == rotation.source.high == 16777217
    assert translation.low == 50331648
    assert rotation.high == np.float32(2**24 * pi / 180)


@pytest.mark.parametrize(('unit', 'low', 'high'), [
    ('2', '0', '2e38'), ('1e-20', '1e-30', '1'), ('1', '16777217', '16777216'),
])
def test_float32_rejects_lost_range(unit, low, high):
    body = f'''(metersPerUnit={unit}) def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transX"]) {{
        float limit:transX:physics:low={low}; float limit:transX:physics:high={high}
    }}'''
    assert read(body)[0].axes[0].state == ('locked' if float(low) > float(high) else 'limited')
    with pytest.raises(ValueError, match='/J.*transX'):
        read(body, np.float32)


def test_unsupported_precision():
    with pytest.raises(ValueError, match='dtype'):
        read('', np.float16)


def test_empty_scene_and_unlimited_joint():
    check('def Scope "W" {}', [])
    check('def PhysicsJoint "J" {}', [('/J', {})])


@pytest.mark.parametrize('reverse', [False, True])
def test_six_axes(reverse):
    schemas = ['rotZ', 'transY', 'transX', 'rotY', 'transZ', 'rotX']
    fields = [
        'float limit:transZ:physics:high = -2',
        'float limit:rotY:physics:low = 90',
        'float limit:transX:physics:high = 12',
        'float limit:rotX:physics:low = -180',
        'float limit:transY:physics:low = 0',
        'float limit:rotX:physics:high = 45',
        'float limit:transX:physics:low = -3',
        'float limit:rotY:physics:high = -30',
    ]
    if reverse:
        schemas.reverse()
        fields.reverse()
    instances = ', '.join(f'"PhysicsLimitAPI:{axis}"' for axis in schemas)
    check(f'''(metersPerUnit = .25)
        def PhysicsJoint "Mixed" (prepend apiSchemas=[{instances}]) {{ {'; '.join(fields)} }}''', [
        ('/Mixed', {
            'transX': ('limited', -.75, 3, True, True),
            'transY': ('lower', 0, inf, True, False),
            'transZ': ('upper', -inf, -.5, False, True),
            'rotX': ('limited', -pi, pi / 4, True, True),
            'rotY': ('locked', pi / 2, -pi / 6, True, True),
            'rotZ': FREE,
        }),
    ])


def test_same_leaf_different_paths():
    check('''def Scope "Left" { def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transX"]) {
        float limit:transX:physics:low=-25 } }
        def Xform "Right" { def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transX"]) {
        float limit:transX:physics:high=75 } }''', [
        ('/Left/J', {'transX': ('lower', -.25, inf, True, False)}),
        ('/Right/J', {'transX': ('upper', -inf, .75, False, True)}),
    ])


def test_parent_and_child():
    check('''def PhysicsJoint "Z" (apiSchemas=["PhysicsLimitAPI:rotZ"]) {
        def PhysicsJoint "Child" (apiSchemas=["PhysicsLimitAPI:rotZ"]) {
            float limit:rotZ:physics:high=0
        }
        float limit:rotZ:physics:low=-90
    } def PhysicsJoint "A" {}''', [
        ('/Z', {'rotZ': ('lower', -pi / 2, inf, True, False)}),
        ('/Z/Child', {'rotZ': ('upper', -inf, 0, False, True)}),
        ('/A', {}),
    ])


def test_free_sources():
    tables = check('''def PhysicsJoint "Bare" {}
        def PhysicsJoint "Empty" (apiSchemas=["PhysicsLimitAPI:rotY"]) {}
        def PhysicsJoint "Explicit" (apiSchemas=["PhysicsLimitAPI:rotY"]) {
            float limit:rotY:physics:low=-inf; float limit:rotY:physics:high=inf
        }''', [('/Bare', {}), ('/Empty', {'rotY': FREE}), ('/Explicit', {'rotY': FREE})])
    empty, explicit = (table.axes[4].source for table in tables[1:])
    assert (empty.has_low, empty.has_high) == (False, False)
    assert (explicit.low, explicit.high) == (-inf, inf)


@pytest.mark.parametrize(('unit', 'distance'), [('1', 10), ('.001', .01), ('.0254', .254), ('100', 1000)])
def test_units(unit, distance):
    check(f'''(metersPerUnit={unit})
        def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transY", "PhysicsLimitAPI:rotY"]) {{
            float limit:transY:physics:low=-10
            float limit:rotY:physics:high=360
        }}''', [('/J', {
        'transY': ('lower', -distance, inf, True, False),
        'rotY': ('upper', -inf, 2 * pi, False, True),
    })])


@pytest.mark.parametrize(('low', 'high', 'expected'), [
    ('0', '0', ('limited', 0, 0, True, True)),
    ('25', '25', ('limited', .25, .25, True, True)),
    ('5', '-2', ('locked', .05, -.02, True, True)),
    ('inf', '-inf', ('locked', inf, -inf, False, False)),
    ('-inf', '-25', ('upper', -inf, -.25, False, True)),
    ('50', 'inf', ('lower', .5, inf, True, False)),
])
def test_special_ranges(low, high, expected):
    check(f'''def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transZ"]) {{
        float limit:transZ:physics:low={low}; float limit:transZ:physics:high={high}
    }}''', [('/J', {'transZ': expected})])


@pytest.mark.parametrize('unit', ['0', '-1', 'nan', 'inf', '-inf'])
def test_invalid_unit(unit):
    with pytest.raises(ValueError, match='metersPerUnit'):
        read(f'(metersPerUnit={unit})')


@pytest.mark.parametrize('axis', ['distance', 'rotx', 'X', 'transW'])
def test_unknown_axis_without_bounds(axis):
    with pytest.raises(ValueError, match=f'/J.*{axis}'):
        read(f'def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:{axis}"]) {{}}')


@pytest.mark.parametrize(('body', 'reason'), [
    ('def PhysicsJoint "J" {} def PhysicsJoint "J" {}', 'duplicate prim'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotX", "PhysicsLimitAPI:rotX"]) {}', 'duplicate.*rotX'),
    ('def PhysicsJoint "J" {float limit:rotX:physics:high=1}', 'no PhysicsLimitAPI'),
    ('def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:rotX"]) {float limit:rotX:physics:low=1; '
     'float limit:rotX:physics:low=2}', 'duplicate.*low'),
])
def test_conflicts(body, reason):
    with pytest.raises(ValueError, match=reason):
        read(body)


@pytest.mark.parametrize(('side', 'value', 'unit'), [
    ('low', 'nan', '1'), ('high', 'nan', '1'), ('low', 'inf', '1'), ('high', '-inf', '1'),
    ('low', '-4e38', '.001'), ('high', '2', '1e308'), ('low', '1e-30', '1e-310'),
])
@pytest.mark.parametrize('dtype', [float, np.float32])
def test_invalid_limits(side, value, unit, dtype):
    with pytest.raises(ValueError, match='/J.*transX'):
        read(f'''(metersPerUnit={unit}) def PhysicsJoint "J" (apiSchemas=["PhysicsLimitAPI:transX"]) {{
            float limit:transX:physics:{side}={value}
        }}''', dtype)
