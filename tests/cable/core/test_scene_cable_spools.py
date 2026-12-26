import numpy as np
import pytest

from neuron_sim.cable.core.scene_cable_spools import load_cable_spools


def _spool(**changes):
    return dict(ends=(6, 1), spool_end=0, axis=(0, -3, 4), winding=1,
                min_length=0.5, length=2, max_length=5) | changes


def test_hand_computed_path_table():
    table = load_cable_spools([
        _spool(guides=[3, 7, 2], winding=-1),
        _spool(ends=(0, 4), spool_end=1, axis=[-5, 0, 0], length=0.5),
        _spool(ends=(6, 1), guides=[7, 3], spool_end=1, winding=-1,
               axis=(0, 0, 9), length=8, min_length=1, max_length=8),
    ], nnode=8)
    for field in (table.pathadr, table.pathnum, table.pathnode, table.spool_end, table.winding):
        assert field.dtype == np.int32
    for field in (table.axis, table.length, table.min_length, table.max_length):
        assert field.dtype == np.float32
    np.testing.assert_array_equal(table.pathadr, [[0, 5], [10, 12], [14, 18]])
    np.testing.assert_array_equal(table.pathnum, [5, 2, 4])
    np.testing.assert_array_equal(table.pathnode, [
        6, 3, 7, 2, 1, 1, 2, 7, 3, 6,
        4, 0, 0, 4,
        1, 3, 7, 6, 6, 7, 3, 1,
    ])
    np.testing.assert_array_equal(table.spool_end, [0, 1, 1])
    np.testing.assert_array_equal(table.winding, [-1, 1, -1])
    np.testing.assert_array_equal(table.axis, np.float32([[0, -0.6, 0.8], [-1, 0, 0], [0, 0, 1]]))
    np.testing.assert_array_equal(table.min_length, [0.5, 0.5, 1])
    np.testing.assert_array_equal(table.length, [2, 0.5, 8])
    np.testing.assert_array_equal(table.max_length, [5, 5, 8])


@pytest.mark.parametrize('end, expected', [(0, [6, 4, 2, 1]), (1, [1, 2, 4, 6])])
@pytest.mark.parametrize('sign', [-1, 1])
def test_winding_is_independent_of_spool_end(end, expected, sign):
    table = load_cable_spools([_spool(spool_end=end, guides=(4, 2), winding=sign)], 7)
    np.testing.assert_array_equal(table.winding, [sign])
    np.testing.assert_array_equal(table.pathnode[:4], expected)
    np.testing.assert_array_equal(table.pathnode[4:], expected[::-1])
    np.testing.assert_array_equal(table.axis, np.float32([[0, -0.6, 0.8]]))


@pytest.mark.parametrize('scale', [1e-300, 1e300, np.float32(2)])
def test_oblique_axis(scale):
    table = load_cable_spools([_spool(axis=[2 * scale, -scale, 2 * scale])], 7)
    np.testing.assert_array_equal(table.axis, np.float32([[2/3, -1/3, 2/3]]))


@pytest.mark.parametrize('lower, initial, upper', [(0, 0, 0), (0, 0, 1), (0, 1, 1), (2.5, 2.5, 2.5)])
def test_closed_limits(lower, initial, upper):
    table = load_cable_spools([_spool(min_length=lower, length=initial, max_length=upper)], 7)
    np.testing.assert_array_equal(table.min_length, [lower])
    np.testing.assert_array_equal(table.length, [initial])
    np.testing.assert_array_equal(table.max_length, [upper])


def test_snapshot_does_not_mutate_or_alias_input():
    axis = np.array([0, 0, -4], np.float32)
    guides = np.array([4, 3], np.int32)
    table = load_cable_spools([_spool(axis=axis, guides=guides, spool_end=np.int32(1))], np.int64(7))
    np.testing.assert_array_equal(axis, [0, 0, -4])
    np.testing.assert_array_equal(guides, [4, 3])
    axis[:] = 0
    guides[:] = 0
    np.testing.assert_array_equal(table.axis, [[0, 0, -1]])
    np.testing.assert_array_equal(table.pathnode, [1, 3, 4, 6, 6, 4, 3, 1])


def test_empty_scene():
    table = load_cable_spools([], 0)
    assert table.axis.shape == (0, 3)
    assert table.pathadr.shape == (0, 2)
    assert table.pathnum.shape == table.pathnode.shape == table.length.shape == (0,)


@pytest.mark.parametrize('ends, guides', [((6, 1), [3, 2]), ((1, 6), [2, 3])])
def test_duplicate_path_across_spools(ends, guides):
    with pytest.raises(ValueError, match=r'spools\[1\]: duplicate path of spools\[0\]'):
        load_cable_spools([_spool(guides=[3, 2]), _spool(ends=ends, guides=guides, winding=-1, spool_end=1)], 7)


@pytest.mark.parametrize('field, value', [
    ('axis', [0, 0, 0]), ('axis', [1, 2]), ('axis', [[1, 2, 3]]), ('axis', [1, np.nan, 0]),
    ('axis', [np.inf, 0, 1]), ('axis', [True, 0, 0]), ('axis', ['1', 0, 0]),
    ('winding', 0), ('winding', 2), ('winding', True), ('winding', -0.5),
    ('spool_end', -1), ('spool_end', 2), ('spool_end', 0.0), ('spool_end', False),
    ('length', np.nan), ('length', -1), ('length', 0.499), ('length', 5.001), ('length', [2]),
    ('min_length', -0.1), ('min_length', 6), ('max_length', np.inf), ('max_length', 1e50),
    ('ends', [1]), ('ends', [0, 7]), ('guides', [-1]), ('guides', [2.0]), ('guides', {2, 3}),
    ('guides', [False]), ('guides', [7]),
])
def test_invalid_field_identifies_record(field, value):
    with pytest.raises(ValueError, match=rf'spools\[1\].*{field}'):
        load_cable_spools([_spool(ends=(0, 2)), _spool(**{field: value})], 7)


@pytest.mark.parametrize('changes', [dict(ends=(1, 1)), dict(guides=[2, 3, 2]), dict(guides=[1])])
def test_repeated_path_node(changes):
    with pytest.raises(ValueError, match='repeated node'):
        load_cable_spools([_spool(**changes)], 7)


def test_explicit_fields():
    spec = _spool()
    del spec['length']
    with pytest.raises(ValueError, match='missing.*length'):
        load_cable_spools([spec], 7)
    with pytest.raises(ValueError, match='unknown.*guide'):
        load_cable_spools([_spool(guide=[2])], 7)
