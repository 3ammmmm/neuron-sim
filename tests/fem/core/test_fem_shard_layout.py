from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_shard_layout, step_fem
from neuron_sim.sim import Sim
from neuron_sim.fem.core import fem_step_state as fem
from tests.fem.core.test_fem_step_state import _case


def _start(count=7, history=False, dtype=np.float32):
    mesh, data = _case(count, dtype)
    sim = Sim('<mujoco/>', count, dtype=dtype)
    step_fem.enable(sim, mesh, data, history=history)
    return sim


@pytest.mark.parametrize('history', [False, True])
def test_ownership(history):
    sim = _start(history=history)
    desc = fem_shard_layout.build(sim._model, sim._data, 2)
    inputs = {'env_id', 'fixed', 'valid', 'acceleration', 'density', 'dt'}
    if history:
        inputs.add('inv_mass')
    state = {'position', 'velocity', 'temperature', 'history', 'plastic_strain', 'equivalent_plastic_strain'}
    assert desc.shapes.keys() == inputs | state
    assert desc.fields.keys() == {spec.name for spec in fem.FIELDS + fem.MODEL_FIELDS}
    writes = fem.HISTORY_BINDING.writes if history else fem.BINDING.writes
    for name, field in desc.fields.items():
        assert field.writable == (name in writes)
        if name in inputs:
            assert field.lifetime == 'input'
        elif name in state:
            assert field.lifetime == 'state'
        elif hasattr(sim._data, name):
            assert field.lifetime == 'scratch'
        else:
            assert field.lifetime == 'model'
        if name not in desc.shapes:
            with pytest.raises(KeyError):
                desc.field(name, 0)
    assert desc.fields['reference'].axes == ('node', 'xyz')
    assert desc.fields['reference'].shape == (6, 3)
    assert desc.fields['position'].axes == ('env', 'node', 'xyz')
    assert desc.fields['position'].shape == (7, 6, 3)
    assert desc.fields['tets'].axes == ('element', 'corner')
    assert desc.fields['fixed'].dtype == np.bool_


def test_shared_corners_and_constraints():
    sim = _start()
    desc = fem_shard_layout.build(sim._model, sim._data, [[6, 1], [3, 5, 0, 2, 4]])
    assert desc.node_ids == (50, 20, 60, 10, 40, 30)
    assert desc.element_ids == (83, 29)
    assert desc.tets == ((3, 1, 5, 4), (0, 2, 3, 1))
    nodes, corners = desc.connected([1, 0])
    assert nodes == (0, 2, 3, 1, 5, 4)
    assert corners == ((0, 1, 2, 3), (2, 3, 4, 5))
    assert desc.connected([]) == ((), ())
    assert desc.connected([0]) == ((3, 1, 5, 4), ((0, 1, 2, 3),))
    fixed = desc.records('fixed', 1, nodes)
    assert [item.local_span.start for item in fixed] == [6, 8, 9, 7, 11, 10]
    assert [sim._data.fixed.flat[item.global_span.start] for item in fixed] == [False, False, True, False, True, False]
    with pytest.raises(ValueError, match='duplicate'):
        desc.records('position', 1, [3, 1, 5, 4, 0, 2, 3, 1])
    with pytest.raises(ValueError, match='duplicate'):
        desc.connected([1, 1])


def test_face_and_edge_sharing():
    mesh, data = _case()
    mesh.ntet = 3
    mesh.tets = np.vstack((mesh.tets, np.array([3, 1, 5, 2], np.int32)))
    mesh.element_id = np.array([83, 29, 77])
    mesh.material_index = np.array([2, 0, 2])
    mesh.material_id = np.array([907, 304, 907])
    arrays = {spec.name: getattr(data, spec.name)[:, [0, 1, 0]].copy() for spec in fem.FIELDS
              if fem.AXES[spec.name][:2] == ('env', 'element')}
    sim = Sim('<mujoco/>', data.nenv)
    step_fem.enable(sim, mesh, data.replace(**arrays), history=True)
    desc = fem_shard_layout.build(sim._model, sim._data, 2)
    assert desc.connected([2, 0, 1]) == ((3, 1, 5, 2, 4, 0), ((0, 1, 2, 3), (0, 1, 2, 4), (5, 3, 0, 1)))
    assert desc.records('history', 6, [2, 0])[0].local_span == slice(72, 81)


def test_multicore_inverse():
    sim = _start()
    groups = [[3, 6], [], [5, 0, 2, 1, 4]]
    desc = fem_shard_layout.build(sim._model, sim._data, groups)
    for name in desc.shapes:
        source = getattr(sim._data, name)
        restored = np.empty_like(source)
        for core, rows in enumerate(groups):
            local = source[rows]
            for row, env in enumerate(rows):
                assert desc.local(env) == (core, row)
                addr = desc.field(name, desc.global_id(core, row))
                assert addr.shard == core
                restored.flat[addr.global_span] = local.flat[addr.local_span]
        assert_array_equal(restored, source)


@pytest.mark.parametrize('count,width', [(0, 1), (1, 1), (128, 1), (129, 1), (129, 2)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_roundtrip(count, width, dtype):
    sim = _start(count, True, dtype)
    data = sim._data
    groups = [list(range(count - 1, -1, -2)) + list(range(count - 2, -1, -2)), []]
    for name in fem.HISTORY:
        value = getattr(data, name)
        value[:] = np.arange(value.size).reshape(value.shape) + 1
    desc = fem_shard_layout.build(sim._model, data, groups, G=width)
    desc.check(sim._model, data, groups, G=width)
    assert desc.shards[0].padded == ((count + 128 * width - 1) // (128 * width)) * 128 * width
    assert desc.shards[1].padded == 0
    if count == 129:
        assert tuple(desc.shards[0].valid(1 if width == 1 else 0)) == tuple(range(128 if width == 1 else 0, 129))
    with pytest.raises(ValueError):
        desc.global_id(0, count)
    for name in desc.shapes:
        source = getattr(data, name)
        assert desc.fields[name].dtype == source.dtype
        local = np.empty_like(source)
        restored = np.empty_like(source)
        for row, env in enumerate(groups[0]):
            assert desc.local(env) == (0, row)
            assert desc.global_id(0, row) == env
            assert desc.env_ids[env] == 300 - env
            addr = desc.field(name, env)
            local.flat[addr.local_span] = source.flat[addr.global_span]
        assert_array_equal(local, source[groups[0]])
        for row in range(count):
            addr = desc.field(name, desc.global_id(0, row))
            restored.flat[addr.global_span] = local.flat[addr.local_span]
        assert_array_equal(restored, source)


def test_unload_preserves_deformation():
    sim = _start()
    reference = sim._model.reference.copy()
    sim.step(2)
    step_fem.set_acceleration(sim, np.zeros_like(sim._data.acceleration))
    sim.step()
    desc = fem_shard_layout.build(sim._model, sim._data, [[3, 6], [5, 0, 2, 1, 4]])
    assert_array_equal(sim._model.reference, reference)
    assert not np.array_equal(sim._data.position[0, 1], reference[1])
    assert_array_equal(sim._data.acceleration, 0)
    for name in ('position', 'velocity'):
        shared, fixed = desc.records(name, 0, [1, 3])
        assert shared.shard == 1
        assert shared.global_span == slice(3, 6)
        assert shared.local_span == slice(21, 24)
        assert fixed.local_span == slice(27, 30)
        assert np.any(getattr(sim._data, name).flat[shared.global_span])


def test_inactive_material_retained():
    sim = _start(history=True)
    sim._data.history[2, 1] = 17
    sim.step()
    desc = fem_shard_layout.build(sim._model, sim._data, [[1, 4, 2], [0, 6, 3, 5]])
    assert not sim._data.valid[2].any()
    second, first = desc.records('history', 2, [1, 0])
    assert second.global_span == slice(45, 54)
    assert first.local_span == slice(36, 45)
    assert_array_equal(sim._data.history.flat[second.global_span], 17)


@pytest.mark.parametrize('fault', ['swap', 'duplicate', 'rewire'])
def test_reject_corrupt_descriptor(fault):
    sim = _start()
    desc = fem_shard_layout.build(sim._model, sim._data, 2)
    if fault == 'swap':
        fields = dict(desc.fields)
        fields['position'], fields['reference'] = fields['reference'], fields['position']
        bad = replace(desc, fields=fields)
    elif fault == 'duplicate':
        bad = replace(desc, node_ids=desc.node_ids + (10, 20))
    else:
        bad = replace(desc, tets=(desc.tets[0], (0, 2, 1, 3)))
    with pytest.raises(ValueError, match='inconsistent'):
        bad.check(sim._model, sim._data, 2)


def test_reject_alias_and_missing_extension():
    sim = Sim('<mujoco/>')
    with pytest.raises(ValueError, match='advance'):
        fem_shard_layout.build(sim._model, sim._data, 1)
    sim = _start(1, dtype=np.float64)
    data = sim._data.replace(position=sim._model.reference[None])
    with pytest.raises(ValueError, match='aliases'):
        fem_shard_layout.build(sim._model, data, 1)
