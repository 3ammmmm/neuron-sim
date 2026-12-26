"""Check each local slot against its independent stable-ID source row."""

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.shard.shard_model_distribution import shard_model_distribution
from neuron_sim.io.randomization.randomize_step.reference import randomize_step

XML = """<mujoco><worldbody>
  <geom type="plane" size="2 2 .1"/>
  <body name="slider" pos="0 0 1"><joint type="slide"/>
    <geom type="sphere" size=".2" mass="3" friction=".7 .01 .001"/>
  </body>
</worldbody></mujoco>"""
equal = np.testing.assert_array_equal


def _sample(model, ids, current=None, selected=None, apply=None):
    dtype = model.dtype
    size = len(ids)
    material = dict(group=np.array([1, 0]), geom_friction=model.geom_friction,
                    geom_solref=model.geom_solref, geom_solimp=model.geom_solimp)
    inertia = dict(body_mass=model.body_mass, body_ipos=model.body_ipos,
                   body_inertia=np.stack([np.diag(row) for row in model.body_inertia]),
                   reference=np.zeros((2, 3), dtype))
    ranges = dict(material_offset=np.tile(np.array([0, .01], dtype), (2, 10, 1)),
                  mass_scale=np.array([[0, 0], [1, 2]], dtype),
                  shape_scale=np.tile(np.array([1, 1.5], dtype), (2, 3, 1)),
                  com_offset=np.tile(np.array([0, .1], dtype), (2, 3, 1)))
    counts = np.arange(size, dtype=np.uint64) * (2**32 + 1)
    if size > 1:
        counts[-1] = 2**64 - 3
    if current is not None:
        counts = current['counts']
    if selected is None:
        selected = np.ones(size, bool)
    result = randomize_step(material=material, inertia=inertia, ranges=ranges, seed=17, channel=9,
                            env_ids=ids, episodes=ids % 4, counts=counts, selected=selected,
                            apply=apply, current=current)
    equal(result['applied'], selected if apply is None else apply)
    return result


def _record(model, ids):
    result = _sample(model, ids)
    return dict(result, model_version=result['history_start'].copy(), model_valid=np.ones(len(ids), bool))


def _check(shards, model, ids, mapping, record):
    assert list(shards) == list(mapping)
    for key, expected_rows in mapping.items():
        shard = shards[key]
        assert shard.shared is model
        equal(shard.global_rows, np.array(expected_rows, np.intp), strict=True)
        equal(shard.env_ids, ids[expected_rows], strict=True)
        assert set(shard.parameters) == set(record)
        for name, values in record.items():
            actual = shard.parameters[name]
            assert not actual.flags.writeable
            assert actual.shape == (len(expected_rows), *values.shape[1:])
            assert actual.dtype == values.dtype
            for slot, row in enumerate(expected_rows):
                original, = np.flatnonzero(record['env_ids'] == ids[row])
                equal(actual[slot], values[original], strict=True, err_msg=name)


@pytest.mark.parametrize('size', [0, 1, 2, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_gather_by_identity(size, dtype):
    compiled = loader.compile_source(XML)
    model = loader.put_model(compiled).cast(dtype)
    ids = np.arange(size, dtype=np.uint32) * 37 + 7001
    record = _record(model, ids[::-1])
    mapping = {8: list(range(1, size, 2))[::-1], 2: list(range(0, size, 2)), 5: []}
    shards = shard_model_distribution(model, env_ids=ids, shard_rows=mapping, record=record)
    _check(shards, model, ids, mapping, record)
    for shard in shards.values():
        equal(shard.shared.body_mass, compiled.body_mass.astype(dtype), strict=True)
        equal(shard.shared.geom_bodyid, compiled.geom_bodyid, strict=True)
        assert not shard.shared.geom_bodyid.flags.writeable


def test_static_only():
    model = loader.put_model(loader.compile_source('<mujoco/>'))
    shards = shard_model_distribution(model, env_ids=[41, 90], shard_rows={'b': [1], 'a': [0]})
    assert shards['b'].shared is shards['a'].shared is model
    assert not shards['a'].parameters
    equal(shards['b'].env_ids, [90])


def test_zero_address_is_not_an_uncommitted_row():
    model = loader.put_model(loader.compile_source(XML))
    ids = np.array([900, 11, 4], np.uint32)
    record = _sample(model, ids, selected=np.array([True, True, False]), apply=np.array([True, False, False]))
    record.update(model_version=np.zeros(3, np.uint64), model_valid=np.array([True, False, False]))
    shards = shard_model_distribution(model, env_ids=ids, shard_rows={2: [1, 2, 0]}, record=record)
    local = shards[2].parameters
    equal(local['model_valid'], [False, False, True])
    equal(local['history_valid'], [True, False, True])
    equal(local['body_mass'][:2], [[0, 3], [0, 3]])
    assert local['body_mass'][2, 1] > 3


def test_partial_redraw_and_draw_only():
    model = loader.put_model(loader.compile_source(XML)).cast(np.float32)
    ids = np.array([501, 10, 13, 2**32 - 1, 8, 32, 19], np.uint32)
    first = _record(model, ids)
    mapping = {4: [6, 3, 1], 0: [5, 2, 0, 4]}
    old = shard_model_distribution(model, env_ids=ids, shard_rows=mapping, record=first)
    selected = np.array([True, True, False, False, False, True, True])
    apply = np.array([False, True, False, False, False, False, True])
    new = _sample(model, ids, first, selected, apply)
    version = first['model_version'].copy()
    version[[1, 6]] = [2**32 + 35, 31]
    new.update(model_version=version, model_valid=np.ones(7, bool))
    shards = shard_model_distribution(model, env_ids=ids, shard_rows=mapping, record=new)
    _check(shards, model, ids, mapping, new)
    _check(old, model, ids, mapping, first)
    equal(shards[0].parameters['body_mass'], first['body_mass'][[5, 2, 0, 4]])
    assert np.all(shards[4].parameters['body_mass'][[0, 2], 1] != first['body_mass'][[6, 1], 1])
    equal(shards[0].parameters['model_version'], [5 * (2**32 + 1), 2 * (2**32 + 1), 0, 4 * (2**32 + 1)])
    new['body_mass'][:] = -1
    mapping[4].reverse()
    ids[:] = 0
    assert np.all(shards[4].parameters['body_mass'][:, 1] > 0)
    equal(shards[4].global_rows, [6, 3, 1])
    equal(shards[4].env_ids, [19, 2**32 - 1, 10])
    with pytest.raises(TypeError):
        shards[4].parameters['body_mass'] = None
    with pytest.raises(ValueError):
        shards[4].global_rows[0] = 0


@pytest.mark.parametrize('rows', [[[0], [0]], [[0]], [[1, 0], [0]], [[-1, 0]], [[0, 2]],
                                  [[0, True]], [[0., 1.]], [[[0, 1]]]])
def test_invalid_partition(rows):
    model = loader.put_model(loader.compile_source(XML))
    with pytest.raises(ValueError):
        shard_model_distribution(model, env_ids=[3, 4], shard_rows=dict(enumerate(rows)))


@pytest.mark.parametrize('fault', ['stale', 'broadcast', 'duplicate', 'missing', 'precision', 'invalid'])
def test_bad_record(fault):
    model = loader.put_model(loader.compile_source(XML))
    ids = np.array([7, 11], np.uint32)
    record = _record(model, ids)
    if fault == 'stale':
        record['model_version'][1] = 0
    elif fault == 'broadcast':
        record['body_mass'] = record['body_mass'][:1]
    elif fault == 'duplicate':
        record['env_ids'][1] = 7
    elif fault == 'missing':
        del record['geom_solref']
    elif fault == 'precision':
        record['body_ipos'] = record['body_ipos'].astype(np.float32)
    else:
        record['model_valid'][0] = False
    with pytest.raises(ValueError):
        shard_model_distribution(model, env_ids=ids, shard_rows={0: [1, 0]}, record=record)
