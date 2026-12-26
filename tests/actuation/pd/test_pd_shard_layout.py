"""Independent identity joins for implicit drive inputs, history and inertia."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.actuation.pd import pd_shard_layout as layout
from tests.runtime.shard.test_shard_model_distribution import XML, _record, _sample

DRIVE = ('actuator_force', 'pd_last_error', 'pd_last_target_velocity', 'pd_last_force')
TARGETS = ('pd_target_length', 'pd_target_velocity', 'pd_kp', 'pd_kd')
XML_PD = XML.replace('<joint ', '<joint name="axis" ').replace(
    '</mujoco>', '<actuator><motor joint="axis"/></actuator></mujoco>')
equal = np.testing.assert_array_equal


def _case(size=7, dtype=np.float32):
    model = loader.put_model(loader.compile_source(XML_PD)).cast(dtype)
    ids = np.arange(size, dtype=np.uint32) * 17 + 41
    old = np.roll(ids, 2)
    history = dict(env_ids=old, **{name: old[:, None].astype(dtype) + 10 * index
                                  for index, name in enumerate(DRIVE)})
    values = ids[:, None].astype(dtype)
    inputs = {name: values + index for index, name in enumerate((*TARGETS, 'qvel', 'actuator_length'))}
    inputs.update(qfrc_applied=-values, actuator_moment=values[:, :, None] + 8,
                  mass_response=values[:, :, None] + 9, pd_selected=values % 2 == 0,
                  pd_enabled=values % 3 != 0, pd_xquat=np.empty((size, 0, 4), dtype),
                  pd_target_xquat=np.empty((size, 0, 4), dtype), model_version=np.zeros(size, np.uint64),
                  model_valid=np.zeros(size, bool))
    order = np.arange(size)[::-1]
    return model, dict(env_ids=ids, shard_rows={8: order[:128], 3: order[128:], 5: []},
                       inputs=inputs, history=history)


@pytest.mark.parametrize('size', [0, 1, 7, 128, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_slots(size, dtype):
    model, frame = _case(size, dtype)
    shards = layout.build(model, **frame)
    layout.validate(shards, model, **frame)
    assert set(shards) == {8, 3, 5}
    for key, rows in frame['shard_rows'].items():
        part = shards[key]
        equal(part.global_rows, rows)
        ids = np.array([41 + 17 * int(row) for row in rows], np.uint32)
        equal(part.env_ids, ids, strict=True)
        values = ids[:, None].astype(dtype)
        for index, name in enumerate(DRIVE):
            equal(part.history[name], values + 10 * index, strict=True)
        for index, name in enumerate(TARGETS):
            equal(part.inputs[name], values + index, strict=True)
        equal(part.inputs['qfrc_applied'], -values, strict=True)
        equal(part.inputs['mass_response'], values[:, :, None] + 9, strict=True)
        assert set(part.history) == set(DRIVE)
        assert set(part.outputs) == {*DRIVE, 'pd_valid', 'qfrc_actuator'}
        assert len(part.outputs) == 6
        assert part.acceleration_inputs == ('qfrc_actuator', 'qfrc_applied')
        assert 'qfrc_actuator' not in part.inputs


def test_orientation_targets():
    _, frame = _case(4)
    motor = '<motor joint="axis"/>'
    model = loader.put_model(loader.compile_source(XML_PD.replace(motor, motor * 3))).cast(np.float32)
    model = replace(model, arrays={**model.arrays, 'pd_orientation': np.array([[2, 0, 1]])})
    inputs = frame['inputs']
    for name in (*TARGETS, 'actuator_length', 'actuator_moment', 'pd_selected', 'pd_enabled'):
        inputs[name] = inputs[name].repeat(3, axis=1)
    for name in DRIVE:
        frame['history'][name] = frame['history'][name].repeat(3, axis=1)
    inputs['pd_xquat'] = np.eye(4, dtype=np.float32)[:, None, :]
    inputs['pd_target_xquat'] = -inputs['pd_xquat']
    frame['shard_rows'] = {1: [2, 0], 4: [1, 3]}
    shards = layout.build(model, **frame)
    equal(shards[1].inputs['pd_target_xquat'][:, 0], [[0, 0, -1, 0], [-1, 0, 0, 0]])
    inputs['pd_target_xquat'][2] *= -1
    with pytest.raises(ValueError, match='pd_target_xquat'):
        layout.validate(shards, model, **frame)


def test_repartition_update_and_withdrawal():
    model, frame = _case()
    ids = frame['env_ids']
    inputs = frame['inputs']
    record = _record(model, ids[::-1].copy())
    frame['record'] = record
    inputs['model_version'][:] = record['model_version'][::-1]
    inputs['model_valid'][:] = True
    first = layout.build(model, **frame)[8]
    selected = np.array([False, True, True, False, True, False, False])
    next_record = _sample(model, record['env_ids'], current=record, selected=selected)
    versions = np.where(selected, next_record['history_start'], record['model_version'])
    frame['record'] = dict(next_record, model_version=versions, model_valid=record['model_valid'])
    inputs['model_version'][:] = versions[::-1]
    inputs['mass_response'][selected[::-1]] *= 2
    inputs['pd_target_length'][::2] += 100
    inputs['qfrc_applied'][:] = 0
    frame['shard_rows'] = {3: [1, 5, 0], 8: [4, 6, 3, 2]}
    shards = layout.build(model, **frame)
    layout.validate(shards, model, **frame)
    equal(first.inputs['qfrc_applied'][:, 0], -ids[::-1].astype(np.float32))
    equal(first.inputs['pd_target_length'][:, 0], ids[::-1])
    assert np.any(versions > 2**32)
    for key, rows in frame['shard_rows'].items():
        part = shards[key]
        for slot, row in enumerate(rows):
            identity = int(ids[row])
            source = 6 - row
            expected = next_record if selected[source] else record
            for name in ('body_mass', 'body_ipos', 'body_inertia'):
                equal(part.parameters[name][slot], expected[name][source], strict=True)
            assert part.parameters['model_version'][slot] == expected['history_start'][source]
            assert part.inputs['mass_response'][slot, 0, 0] == (identity + 9) * (2 if selected[source] else 1)
            assert part.inputs['pd_target_length'][slot, 0] == identity + (100 if row % 2 == 0 else 0)
            assert part.inputs['qfrc_applied'][slot, 0] == 0
            assert part.history['actuator_force'][slot, 0] == identity


@pytest.mark.parametrize('group,name', [('inputs', 'pd_target_length'), ('inputs', 'pd_target_velocity'),
                                        ('inputs', 'qfrc_applied'), ('history', 'pd_last_force'),
                                        ('parameters', 'model_version')])
def test_wrong_association(group, name):
    model, frame = _case()
    shards = dict(layout.build(model, **frame))
    values = dict(getattr(shards[8], group))
    values[name] = values[name].copy()
    values[name][0] += 1
    shards[8] = replace(shards[8], **{group: values})
    with pytest.raises(ValueError, match=name):
        layout.validate(shards, model, **frame)


@pytest.mark.parametrize('field', ['outputs', 'acceleration_inputs', 'history'])
def test_no_double_commit(field):
    model, frame = _case()
    shards = dict(layout.build(model, **frame))
    part = shards[8]
    bad = (dict(part.history, qfrc_applied=part.inputs['qfrc_applied']) if field == 'history'
           else (*getattr(part, field), 'qfrc_applied'))
    shards[8] = replace(part, **{field: bad})
    with pytest.raises(ValueError):
        layout.validate(shards, model, **frame)


@pytest.mark.parametrize('name', ['model_version', 'model_valid'])
def test_stale_response(name):
    model, frame = _case()
    frame['record'] = _record(model, frame['env_ids'])
    for tag in ('model_version', 'model_valid'):
        frame['inputs'][tag][:] = frame['record'][tag]
    frame['inputs'][name][1] = 0
    with pytest.raises(ValueError, match=name):
        layout.build(model, **frame)


def test_duplicate_history():
    model, frame = _case()
    frame['history']['env_ids'][0] = frame['history']['env_ids'][1]
    with pytest.raises(ValueError, match='identities'):
        layout.build(model, **frame)
