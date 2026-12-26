"""Host geometry of the partitions-per-environment layout (P), checked without a device or the simulator.

With P = 1 (the default) every helper gives today's layout: one environment per SBUF partition, ``128 * G``
environments per launch. With P > 1 one environment spans P partitions, a launch covers ``128 / P``
environments, and a field is laid out by its ``tile``: a wide field splits its leading axis over the
environment's partitions (element ``i`` in partition ``i % P``, row ``i // P``), a replicated field copies the
environment's value into each partition and a compact field keeps one HBM row per environment.
"""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.layout import FieldSpec, Placement
from neuron_sim.types import make_data_class

POINTS = FieldSpec('test_points', (10, 3), 'real', 'state', 'test_points', tile='wide')
LIMIT = FieldSpec('test_limit', (2,), 'real', 'state', 'test_limit', tile='compact')
SPEED = FieldSpec('test_speed', (3,), 'real', 'state', 'test_speed', tile='replicated')
PLAIN = FieldSpec('test_plain', (4,), 'real', 'state', 'test_plain')


def _scaled(P):
    return SimpleNamespace(stat={layout.PARTITIONS: P} if P != 1 else {})


@pytest.mark.parametrize('group', [1, 2, 4])
def test_one_partition_keeps_the_batch(group):
    assert layout.envs_per_batch(group) == layout.envs_per_batch(group, 1) == 128 * group
    for nenv in (0, 1, 128 * group, 128 * group + 1, 1000):
        assert layout.batch_count(nenv, group) == -(-nenv // (128 * group))


@pytest.mark.parametrize('P,envs', [(1, 128), (2, 64), (4, 32), (32, 4), (128, 1)])
def test_launches_with_partitions(P, envs):
    assert layout.envs_per_batch(1, P) == envs
    for nenv in (0, 1, 3, 31, 32, 33, 129, 300):
        assert layout.batch_count(nenv, 1, P) == -(-nenv * P // 128)


@pytest.mark.parametrize('P', [0, 3, 5, 256, True, 2.0])
def test_partitions_must_divide_128(P):
    with pytest.raises((ValueError, TypeError)):
        layout.envs_per_batch(1, P)


def test_packing_and_spanning_exclude_each_other():
    with pytest.raises(ValueError, match='G and P cannot both exceed 1'):
        layout.envs_per_batch(2, 2)
    with pytest.raises(ValueError, match='G and P cannot both exceed 1'):
        Placement(2, 'wide').rows(2)


def test_default_placement():
    assert Placement() == layout.DEFAULT_PLACEMENT
    for tile in layout.TILES:
        item = Placement(1, tile, 7.0)
        assert item == Placement() and item.tile == 'env' and item.fill is None
    assert Placement().rows(4) == 512 and Placement().envs(4) == 512
    assert Placement().row_tail((10, 3)) == (10, 3)
    array = np.arange(12.).reshape(4, 3)
    np.testing.assert_array_equal(Placement().spread(array), array)
    np.testing.assert_array_equal(Placement().join(array, 4, (3,)), array)


def test_placement_values():
    with pytest.raises(ValueError, match='keeps one partition per environment'):
        Placement(4, 'env')
    with pytest.raises(ValueError, match='unknown tile layout'):
        Placement(4, 'sideways')
    assert Placement(4, 'wide', 0) == Placement(4, 'wide', 0.0) != Placement(4, 'wide')
    assert Placement(4, 'wide', 0).fill == 0.0 and type(Placement(4, 'wide', 0).fill) is float
    assert Placement(4, 'replicated', 7.0) == Placement(4, 'replicated') and Placement(4, 'compact', 7.0).fill is None
    with pytest.raises(ValueError, match='NaN'):
        Placement(4, 'wide', float('nan'))
    assert Placement(4, 'wide') != Placement(4, 'replicated')
    assert Placement(4, 'wide') != Placement(8, 'wide')
    with pytest.raises(ValueError, match='leading axis'):
        Placement(4, 'wide').row_tail(())


def test_field_spec_checks_its_layout():
    """A tile typo, a tile tail on a spanning field and a fill on a field that is not wide fail at construction."""
    with pytest.raises(ValueError, match='unknown tile layout'):
        FieldSpec('test_bad', (3,), 'real', 'state', 'test_bad', tile='wdie')
    with pytest.raises(ValueError, match='cannot have a tile_tail'):
        FieldSpec('test_bad', (3,), 'real', 'state', 'test_bad', tile='wide', tile_tail=(1, 3))
    with pytest.raises(ValueError, match='tile_fill pads a "wide" field'):
        FieldSpec('test_bad', (3,), 'real', 'state', 'test_bad', tile='replicated', tile_fill=0.0)
    with pytest.raises(ValueError, match='tile_fill pads a "wide" field'):
        FieldSpec('test_bad', (3,), 'real', 'state', 'test_bad', tile_fill=0.0)
    with pytest.raises(ValueError, match='NaN'):
        FieldSpec('test_bad', (3,), 'real', 'state', 'test_bad', tile='wide', tile_fill=float('nan'))
    assert FieldSpec('test_ok', (3,), 'real', 'state', 'test_ok', tile_tail=(3,)).tile == 'env'
    assert FieldSpec('test_ok', (3,), 'real', 'state', 'test_ok', tile='wide', tile_fill=-1.0).tile_fill == -1.0


@pytest.mark.parametrize('P', [2, 4, 128])
def test_wide_layout_positions(P):
    envs, count = 128 // P, 10
    values = np.arange(envs * count * 3, dtype=np.float32).reshape(envs, count, 3)
    item = Placement(P, 'wide')
    rows = -(-count // P)
    stored = item.spread(values)
    assert stored.shape == item.hbm_shape((count, 3)) == (128, rows, 3)
    for env in range(envs):
        for element in range(rows * P):
            source = element if element < count else 0
            np.testing.assert_array_equal(stored[env * P + element % P, element // P], values[env, source])
    np.testing.assert_array_equal(item.join(stored, envs, (count, 3)), values)
    np.testing.assert_array_equal(item.join(stored.reshape(128, -1), envs, (count, 3)), values)


def test_wide_fill():
    item = Placement(4, 'wide', 0.0)
    values = np.ones((32, 5), np.int32)
    stored = item.spread(values)
    assert stored.shape == (128, 2) and stored.dtype == np.int32
    np.testing.assert_array_equal(stored.reshape(32, 4, 2), np.broadcast_to(layout.wide_valid(5, 4, np.int32),
                                                                            (32, 4, 2)))
    np.testing.assert_array_equal(item.join(stored, 32, (5,)), values)


@pytest.mark.parametrize('count,P', [(10, 4), (8, 4), (1, 128), (0, 4), (300, 128)])
def test_wide_valid(count, P):
    mask = layout.wide_valid(count, P)
    assert mask.shape == (P, layout.wide_rows(count, P))
    assert mask.sum() == count
    for partition in range(P):
        for row in range(mask.shape[1]):
            assert mask[partition, row] == (row * P + partition < count)


def test_empty_wide_axis():
    item = Placement(4, 'wide')
    values = np.zeros((32, 0, 3), np.float32)
    stored = item.spread(values)
    assert stored.shape == (128, 0, 3)
    assert item.join(stored, 32, (0, 3)).shape == (32, 0, 3)


def test_replicated_and_compact():
    values = np.arange(32 * 3, dtype=np.float32).reshape(32, 3)
    copies = Placement(4, 'replicated')
    stored = copies.spread(values)
    assert stored.shape == copies.hbm_shape((3,)) == (128, 3)
    np.testing.assert_array_equal(stored.reshape(32, 4, 3), np.broadcast_to(values[:, None], (32, 4, 3)))
    np.testing.assert_array_equal(copies.join(stored, 32, (3,)), values)
    compact = Placement(4, 'compact')
    assert compact.rows() == 32 and compact.hbm_shape((3,)) == (32, 3)
    np.testing.assert_array_equal(compact.spread(values), values)
    np.testing.assert_array_equal(compact.join(values, 32, (3,)), values)


def test_model_partitions():
    assert layout.partitions(None) == 1
    assert layout.partitions(_scaled(1)) == 1
    assert layout.partitions(_scaled(16)) == 16
    with pytest.raises(ValueError):
        layout.partitions(_scaled(3))
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><option timestep="0.5"/></mujoco>'))
    assert layout.with_partitions(model, 1) is model
    wide = layout.with_partitions(model, 8)
    assert wide is not model and layout.partitions(wide) == 8 and layout.PARTITIONS not in model.stat
    assert layout.partitions(layout.with_partitions(wide, 1)) == 1
    assert layout.with_partitions(wide, 8) is wide


def test_choose_partitions():
    assert layout.choose_partitions(lambda P: True) == 1
    assert layout.choose_partitions(lambda P: 1000 // P <= 100) == 16
    assert layout.choose_partitions(lambda P: False) is None


def test_field_placement():
    assert layout.placement(POINTS, _scaled(1)) is layout.DEFAULT_PLACEMENT
    assert layout.placement(PLAIN, _scaled(8)) is layout.DEFAULT_PLACEMENT
    assert layout.placement(POINTS, _scaled(8)) == Placement(8, 'wide')
    assert layout.placement(replace(POINTS, tile_fill=0.0), _scaled(8)).fill == 0.0
    assert layout.placement(LIMIT, _scaled(8)) == Placement(8, 'compact')
    assert layout.placement(SPEED, _scaled(8)) == Placement(8, 'replicated')


@pytest.mark.parametrize('group', [1, 4])
def test_tile_shape_with_one_partition(group):
    for spec in (POINTS, LIMIT, SPEED, PLAIN):
        tail = layout.field_shapes(spec, None)[1]
        assert layout.tile_shape(spec, None, group) == layout.tile_shape(spec, None, group, 1) == (128, group, *tail)
        assert layout.bytes_per_partition(spec, None, group) == 4 * group * int(np.prod(tail))


def test_tile_shape_with_partitions():
    assert layout.tile_shape(POINTS, None, 1, 4) == (128, 1, 3, 3)
    assert layout.bytes_per_partition(POINTS, None, 1, 4) == 36
    assert layout.tile_shape(LIMIT, None, 1, 4) == (128, 1, 2)
    assert layout.tile_shape(SPEED, None, 1, 4) == (128, 1, 3)
    assert layout.tile_shape(PLAIN, None, 1, 4) == (128, 1, 4)
    assert layout.tile_shape(PLAIN, None, 2, 4) == (128, 2, 4)
    with pytest.raises(ValueError, match='G and P cannot both exceed 1'):
        layout.tile_shape(POINTS, None, 2, 4)


@pytest.mark.parametrize('nenv', [1, 31, 32, 33, 129])
def test_pad_with_partitions(nenv):
    data = make_data_class(('test_plain',))(nenv, np.float32, test_plain=np.arange(nenv * 4, dtype=np.float32)
                                            .reshape(nenv, 4))
    padded, valid = layout.pad(data, 1, 4)
    assert padded.nenv == -(-nenv // 32) * 32
    np.testing.assert_array_equal(valid, np.arange(padded.nenv) < nenv)
    np.testing.assert_array_equal(padded.test_plain[:nenv], data.test_plain)
    np.testing.assert_array_equal(padded.test_plain[nenv:], np.broadcast_to(data.test_plain[0],
                                                                            (padded.nenv - nenv, 4)))
    default, mask = layout.pad(data, 1)
    assert default.nenv == -(-nenv // 128) * 128
    np.testing.assert_array_equal(mask, np.arange(default.nenv) < nenv)
