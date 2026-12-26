from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.core import fem_restart as restart
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.fem.core.fem_batch_state import reference as batch
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from tests.fem.core.test_fem_step_state import _case


def _reorder(model, data, nodes, elements, rows):
    mesh = SimpleNamespace(**vars(model))
    for name in ('node_id', 'source_id', 'reference'):
        setattr(mesh, name, getattr(model, name)[nodes])
    mesh.tets = np.argsort(nodes)[model.tets[elements]]
    mesh.element_id = model.element_id[elements]
    mesh.material_id = model.material_id[elements]
    mesh.material_index = 2 - model.material_index[elements]
    for name in ('material_key', 'plastic', 'parameters', *fem.ELASTIC):
        setattr(mesh, name, getattr(model, name)[::-1].copy())
    values = {'env_id': data.env_id[rows]}
    for spec in fem.FIELDS:
        if spec.name != 'env_id':
            order = nodes if spec.shape[0] == 'nnode' else elements
            values[spec.name] = getattr(data, spec.name)[np.ix_(rows, order)]
    return mesh, data.replace(**values)


def _blank(data):
    return data.replace(**{name: np.full_like(getattr(data, name), -17) for name in fem.STATE})


@pytest.mark.parametrize('nodes', [np.arange(6), np.array([5, 0, 3, 2, 4, 1])])
@pytest.mark.parametrize('elements', [np.arange(2), np.array([1, 0])])
@pytest.mark.parametrize('count', [0, 7, 129])
def test_identity(nodes, elements, count):
    model, data = _case(count)
    model.material_index.fill(0)
    model.material_id.fill(model.material_key[0])
    for offset, name in enumerate(fem.STATE):
        value = getattr(data, name)
        value[:] = np.arange(value.size).reshape(value.shape) + 10000 * offset
    rows = np.arange(count)[::-1]
    mesh, expected = _reorder(model, data, nodes, elements, rows)
    initial = _blank(expected)
    initial.reaction.fill(32)
    initial.inv_mass.fill(4)
    saved = restart.export(model, data)
    data.position.fill(99)
    model.reference.fill(0)
    actual = restart.restore(saved, mesh, initial)
    for spec in fem.FIELDS:
        name = spec.name
        value = getattr(actual, name)
        assert_array_equal(value, getattr(expected if name in fem.STATE else initial, name))
        assert not np.shares_memory(value, getattr(initial, name))
        if name in fem.STATE:
            assert not np.shares_memory(value, saved.fields[name])
            assert_array_equal(getattr(initial, name), -17)


def test_partial_and_fixed():
    model, data = _case(7)
    data.temperature[:, 1] += np.arange(7)
    rows = np.array([3, 0, 6, 2, 4, 1, 5])
    mesh, expected = _reorder(model, data, np.arange(6), np.arange(2), rows)
    initial = _blank(expected)
    initial.env_id[1] = 987
    initial.fixed[0, 1] = True
    initial.valid[2] = False
    reset = np.arange(7) == 2
    result = restart.restore(restart.export(model, data), mesh, initial, reset)
    for name in fem.STATE:
        wanted = getattr(data, name)[rows]
        wanted[1:3] = -17
        if name in fem.MOTION:
            wanted[0, 1] = -17
        assert_array_equal(getattr(result, name), wanted)
    assert_array_equal(result.fixed, initial.fixed)


def _advance(model, data, path):
    if path == 'elastic':
        return fem.elastic_outputs(data, fem_elastic_step(**fem.elastic_inputs(model, data)))
    bound = batch.FemBatch(data.nenv, data.dtype, **fem.batch_fields(model, data))
    return fem.batch_outputs(model, data, batch.step(bound, fem.batch_dt(data)))


@pytest.mark.parametrize('path', ['elastic', 'history'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_resume_shared_nodes(path, dtype):
    model, data = _case(7, dtype)
    first = _advance(model, data, path)
    nodes, elements, rows = np.array([1, 3, 5, 2, 0, 4]), np.array([1, 0]), np.arange(7)[::-1]
    mesh, aligned = _reorder(model, first, nodes, elements, rows)
    initial = _blank(aligned)
    for name in fem.SCRATCH:
        getattr(initial, name).fill(66)
    resumed = restart.restore(restart.export(model, first), mesh, initial)
    assert_array_equal(mesh.tets, [[4, 3, 1, 0], [1, 0, 2, 5]])
    assert resumed.position.shape == (7, 6, 3)
    continuous = first
    for _ in range(2):
        continuous = _advance(model, continuous, path)
        resumed = _advance(mesh, resumed, path)
        _, expected = _reorder(model, continuous, nodes, elements, rows)
        binding = fem.BINDING if path == 'elastic' else fem.HISTORY_BINDING
        for name in (*fem.STATE, *binding.writes):
            assert_array_equal(getattr(resumed, name), getattr(expected, name))
        assert_array_equal(resumed.position[:, 1], data.position[rows, 3])


@pytest.mark.parametrize('field', ['corners', 'reference', 'node_id', 'element_id', 'material_id',
                                   'plastic', 'parameters', 'lame_mu', 'valid'])
def test_incompatible(field):
    model, data = _case()
    saved = restart.export(model, data)
    if field == 'corners':
        model.tets[:] = model.tets[::-1].copy()
    elif field == 'node_id':
        model.node_id[0] = model.source_id[0] = 111
    elif field == 'material_id':
        model.material_index[0] = 1
        model.material_id[0] = model.material_key[1]
    elif field == 'valid':
        data.valid[0, 0] = False
    elif field == 'plastic':
        model.plastic[0] = False
    else:
        getattr(model, field).flat[0] += 1
    before = data.position.copy()
    with pytest.raises(ValueError, match=field):
        restart.restore(saved, model, data)
    assert_array_equal(data.position, before)


@pytest.mark.parametrize('name', fem.HISTORY)
def test_swapped_history(name):
    model, data = _case()
    getattr(data, name)[:, 1] = 3
    saved = restart.export(model, data)
    saved.fields[name][:] = saved.fields[name][:, ::-1].copy()
    with pytest.raises(ValueError, match='checksum'):
        restart.restore(saved, model, data)


@pytest.mark.parametrize('mask', [np.zeros(7, int), np.zeros((7, 1), bool), np.zeros(6, bool)])
def test_invalid_reset(mask):
    model, data = _case()
    with pytest.raises(ValueError, match='reset'):
        restart.restore(restart.export(model, data), model, data, mask)


def test_empty_mesh():
    model, data = _case(1)
    model.nnode = model.ntet = model.nmaterial = 0
    for spec in fem.MODEL_FIELDS:
        setattr(model, spec.name, getattr(model, spec.name)[:0])
    empty = data.replace(**{spec.name: getattr(data, spec.name)[:, :0] for spec in fem.FIELDS if spec.shape})
    result = restart.restore(restart.export(model, empty), model, empty)
    assert result.position.shape == (1, 0, 3)
    assert result.history.shape == (1, 0, 3, 3)
    assert_array_equal(result.env_id, [300])


@pytest.mark.parametrize('name', ['env_id', 'node_id', 'element_id'])
def test_duplicate_identity(name):
    model, data = _case()
    ids = getattr(data if name == 'env_id' else model, name)
    ids[1] = ids[0]
    with pytest.raises(ValueError, match='identity'):
        restart.export(model, data)


def test_precision_mismatch():
    model, data = _case()
    mesh, target = _case(dtype=np.float64)
    with pytest.raises(TypeError, match='precision'):
        restart.check_compatible(restart.export(model, data), mesh, target)


def test_disabled_corner_order():
    model, data = _case()
    data.valid.fill(False)
    saved = restart.export(model, data)
    model.tets[0] = model.tets[0, [1, 2, 0, 3]]
    with pytest.raises(ValueError, match='corners'):
        restart.restore(saved, model, data)
