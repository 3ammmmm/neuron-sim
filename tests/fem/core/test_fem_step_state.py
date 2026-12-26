from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.deformables.build_fem import fem_state
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.fem.core.fem_batch_state import reference as batch
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.runtime import layout


def _case(count=7, dtype=np.float32):
    model = SimpleNamespace(
        nnode=6, ntet=2, nmaterial=3,
        reference=np.array([[0, -1, 0], [1, 0, 0], [0, 0, -1], [0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype),
        tets=np.array([[3, 1, 5, 4], [0, 2, 3, 1]], np.int32),
        node_id=np.array([50, 20, 60, 10, 40, 30]), element_id=np.array([83, 29]),
        material_index=np.array([2, 0]), material_key=np.array([304, 210, 907]), material_id=np.array([907, 304]),
        lame_lambda=np.array([7, 6, 3], dtype), lame_mu=np.array([4, 3, 2], dtype),
        bulk=np.array([2, 1, .5], dtype), shear=np.array([1, .75, .25], dtype),
        plastic=np.array([True, False, False]),
        parameters=np.array([[8, 4, .01, .1, 0], [1, 1, 1, 1, 1], [3, 2, 1, .5, .25]], dtype),
    )
    model.source_id = model.node_id.copy()
    data = fem_state(model, count, dtype)
    data.env_id[:] = 300 - np.arange(count)
    data.position[:] = model.reference
    data.position[:, 1, 0] += .125 + np.arange(count) / 2048
    data.velocity[:, 3, 1] = .25
    data.velocity[:, 0, 2] = -.125
    data.acceleration[:, :, 2] = -2
    data.fixed[:, 3] = True
    data.fixed[1::2, 5] = True
    data.dt.fill(1 / 64)
    data.density[:] = [24, 48]
    data.valid[:] = True
    data.valid[1::3, 0] = False
    data.valid[2::3] = False
    data.inv_mass.fill(.5)
    data.temperature[:] = 270 + np.arange(6)
    data.history[:, 0, 1, 1] = .01
    return model, data


def test_contract():
    model, data = _case(129)
    assert fem.AXES['parameters'] == ('material', 'parameter')
    assert fem.AXES['tets'] == ('element', 'corner')
    assert fem.AXES['reference'] == ('node', 'xyz')
    assert fem.AXES['history'] == ('env', 'element', 'row', 'column')
    assert fem.AXES['reaction'] == ('env', 'node', 'xyz')
    specs = {spec.name: spec for spec in fem.FIELDS}
    assert set(fem.READ_ONLY + fem.STATE + fem.SCRATCH + ('inv_mass',)) == specs.keys()
    assert {'reaction', 'internal_force', 'total_force'} <= set(fem.SCRATCH)
    assert layout.tile_shape(specs['element_force'], model, 2) == (128, 2, 2, 4, 3)
    assert layout.bytes_per_partition(specs['history'], model, 2) == 144
    assert set(fem.ACCUMULATED) == {'nodal_mass', 'nodal_load', 'internal_force'}
    for binding in (fem.BINDING, fem.HISTORY_BINDING):
        assert set(binding.reads + binding.writes) <= specs.keys()
        assert not {'fixed', 'valid', 'env_id', 'temperature'} & set(binding.writes)
        assert not {'reaction', 'total_force', 'internal_force'} & set(binding.reads)
    assert set(fem.BINDING.reads) & set(fem.BINDING.writes) == {'position', 'velocity'}
    assert set(fem.HISTORY_BINDING.reads) & set(fem.HISTORY_BINDING.writes) == {
        'position', 'velocity', 'history', 'plastic_strain', 'equivalent_plastic_strain'}
    assert 'inv_mass' in fem.BINDING.writes and 'inv_mass' not in fem.HISTORY_BINDING.writes
    padded, mask = layout.pad(data, 1)
    assert_array_equal(mask, np.arange(256) < 129)
    restored = layout.unpad(padded, 129)
    for name in specs:
        assert_array_equal(getattr(restored, name), getattr(data, name))


def test_state_fields_do_not_clash_with_simulation_fields():
    """Sim.attach refuses a FEM state or term field named like a simulation field (such as ctrl)."""
    names = [spec.name for spec in fem.FIELDS + fem.TERM_FIELDS]
    assert len(names) == len(set(names))
    assert not set(names) & set(layout.table(None))
    assert not {'nenv', 'dtype', 'replace'} & set(names)
    assert 'fiber_ctrl' in {spec.name for spec in fem.TERM_FIELDS}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 129])
def test_elastic_roundtrip(dtype, count):
    model, data = _case(count, dtype)
    data.reaction.fill(91)
    data.internal_force.fill(-23)
    position, velocity = data.position.copy(), data.velocity.copy()
    for _ in range(2):
        expected = fem_elastic_step(model.reference, model.tets, position, velocity, np.array([3, 7], dtype),
                                    np.array([2, 4], dtype), np.array([.5, 2], dtype), np.array([.25, 1], dtype),
                                    data.density, data.acceleration, data.valid, data.fixed, data.dt)
        before = data
        data = fem.elastic_outputs(before, fem_elastic_step(**fem.elastic_inputs(model, before)))
        position, velocity = expected.nodal.position, expected.nodal.velocity
        fields = dict(expected.nodal._asdict(), reaction=expected.reaction, strain=expected.strain,
                      first_piola=expected.first_piola, second_piola=expected.second_piola,
                      elastic_force=expected.elastic_force, viscous_force=expected.viscous.element_force)
        fields.update({key: value for key, value in expected.mass_load._asdict().items() if key != 'volume'})
        assert set(fields) == set(fem.BINDING.writes)
        for name, value in fields.items():
            assert_array_equal(getattr(data, name), value)
        for name in ('position', 'velocity'):
            assert_array_equal(getattr(data, name)[data.fixed], getattr(before, name)[data.fixed])
        assert_array_equal(data.reaction[data.fixed], -data.total_force[data.fixed])
        assert_array_equal(data.reaction[~data.fixed], 0)
        assert np.any(data.reaction[0, 3])
        assert_array_equal(data.nodal_mass[0], [2, 3, 2, 3, 1, 1])
        assert_array_equal(data.nodal_load[0, :, 2], [-4, -6, -4, -6, -2, -2])
        local = data.elastic_force + data.viscous_force
        assert_array_equal(data.internal_force[:, 3], local[:, 0, 0] + local[:, 1, 2])
        assert_array_equal(data.internal_force[:, 1], local[:, 0, 1] + local[:, 1, 3])
        assert_array_equal(data.total_force[2::3], 0)
        assert_array_equal(data.history, before.history)
        assert not np.shares_memory(data.history, before.history)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 129])
def test_history_roundtrip(dtype, count):
    model, data = _case(count, dtype)
    snapshot = batch.make_state(count, 6, 2, dtype)
    for name in ('reference', 'tets', 'node_id', 'source_id', 'material_id'):
        getattr(snapshot, name)[:] = getattr(model, name)
    for name in ('env_id', 'fixed', 'inv_mass', 'position', 'velocity', 'temperature', 'history'):
        getattr(snapshot, name)[:] = getattr(data, name)
    snapshot.element_id[:] = np.where(data.valid, [83, 29], -1)
    snapshot.plastic[:] = [False, True]
    snapshot.parameters[:] = [[3, 2, 1, .5, .25], [8, 4, .01, .1, 0]]
    for _ in range(2):
        fields = fem.batch_fields(model, data)
        assert set(fields) == set(batch.BINDING.reads)
        for name, value in fields.items():
            assert_array_equal(value, getattr(snapshot, name))
        bound = batch.FemBatch(count, dtype, **fields)
        result = batch.step(bound, fem.batch_dt(data))
        expected = batch.step(snapshot, 1 / 64)
        snapshot = expected.state
        before = data
        data = fem.batch_outputs(model, before, result)
        for name in fem.STATE:
            assert_array_equal(getattr(data, name), getattr(snapshot, name))
        for name in fem.HISTORY:
            assert_array_equal(getattr(data, name)[~data.valid], getattr(before, name)[~data.valid])
            for other in (before, bound, result.state):
                assert not np.shares_memory(getattr(data, name), getattr(other, name))
        assert_array_equal(data.stress, expected.stress)
        assert_array_equal(data.element_force, expected.element_force)
        assert_array_equal(data.internal_force, expected.nodal_force)
        assert_array_equal(data.internal_force[2::3], 0)
        assert_array_equal(data.position[data.fixed], before.position[data.fixed])
        assert_array_equal(data.velocity[data.fixed], before.velocity[data.fixed])
        assert np.any(data.history[0, 0] != before.history[0, 0])
        assert data.equivalent_plastic_strain[0, 1] > 0


@pytest.mark.parametrize('field, value', [
    ('tets', None), ('tets', np.zeros((4, 2), int)), ('reference', np.zeros((7, 6, 3), np.float32)),
    ('parameters', np.zeros((2, 5), np.float32)), ('material_index', np.array([-1, 0])),
    ('material_index', np.array([3, 0])), ('material_id', np.array([304, 907])), ('ntet', -1),
])
def test_invalid_model(field, value):
    model, data = _case()
    setattr(model, field, value)
    with pytest.raises(ValueError):
        fem.elastic_inputs(model, data)


@pytest.mark.parametrize('corner', [-1, 6, 3])
def test_invalid_connection_even_when_disabled(corner):
    model, data = _case()
    data.valid.fill(False)
    model.tets[0, 1] = corner
    with pytest.raises(ValueError):
        fem.batch_fields(model, data)


def test_wrong_axes_and_mask_kind():
    model, data = _case()
    result = fem_elastic_step(**fem.elastic_inputs(model, data))
    with pytest.raises(ValueError, match='reaction'):
        fem.elastic_outputs(data, result._replace(reaction=result.reaction.swapaxes(1, 2)))
    with pytest.raises(ValueError, match='fixed'):
        fem.validate(model, data.replace(fixed=data.valid))
    with pytest.raises(TypeError, match='valid'):
        fem.validate(model, data.replace(valid=data.valid.astype(int)))
    with pytest.raises(ValueError, match='position'):
        fem.validate(model, data.replace(position=data.position.swapaxes(1, 2)))
    data.dt[0, 0] = 0
    with pytest.raises(ValueError, match='uniform'):
        fem.batch_dt(data)


def test_history_alias():
    model, data = _case()
    with pytest.raises(ValueError, match='aliased'):
        fem.batch_fields(model, data.replace(plastic_strain=data.history.view()))
    with pytest.raises(ValueError, match='aliased'):
        fem.validate(model, data.replace(history=np.broadcast_to(data.history[:1], data.history.shape)))
    bound = batch.FemBatch(data.nenv, data.dtype, **fem.batch_fields(model, data))
    result = batch.step(bound, fem.batch_dt(data))
    aliased = result.state.replace(history=result.state.plastic_strain)
    with pytest.raises(ValueError, match='aliased'):
        fem.batch_outputs(model, data, result._replace(state=aliased))


def test_shared_material_keeps_separate_element_history():
    model, data = _case(1)
    model.material_index[:] = 2
    model.material_id[:] = 907
    data.history[0, 1, 1, 1] = .4
    bound = batch.FemBatch(1, data.dtype, **fem.batch_fields(model, data))
    assert_array_equal(bound.parameters[0, 0], bound.parameters[0, 1])
    updated = fem.batch_outputs(model, data, batch.step(bound, fem.batch_dt(data)))
    assert updated.history[0, 1, 1, 1] > updated.history[0, 0, 1, 1]
    updated.history[0, 1] = 0
    assert updated.history[0, 0, 1, 1] > 0


@pytest.mark.parametrize('count', [0, 7])
def test_no_active_elements(count):
    model, data = _case(count)
    data.valid.fill(False)
    data.internal_force.fill(8)
    elastic = fem.elastic_outputs(data, fem_elastic_step(**fem.elastic_inputs(model, data)))
    bound = batch.FemBatch(count, data.dtype, **fem.batch_fields(model, data))
    updated = fem.batch_outputs(model, data, batch.step(bound, fem.batch_dt(data)))
    for result in (elastic, updated):
        assert_array_equal(result.internal_force, 0)
        assert_array_equal(result.history, data.history)
        assert_array_equal(result.velocity, data.velocity)
        assert_array_equal(result.position[:, 0], data.position[:, 0] + data.velocity[:, 0] / 64)
    assert_array_equal(elastic.reaction, 0)
    assert_array_equal(elastic.nodal_mass, 0)


def test_zero_element_capacity():
    model, data = _case(1)
    model.ntet = 0
    for name in ('tets', 'element_id', 'material_id', 'material_index'):
        setattr(model, name, getattr(model, name)[:0])
    data = data.replace(**{name: getattr(data, name)[:, :0] for name in (
        'valid', 'density', 'equivalent_plastic_strain', 'element_mass', 'history', 'plastic_strain',
        'stress', 'strain', 'second_piola', 'first_piola', 'elastic_force', 'viscous_force',
        'element_force', 'element_load')})
    result = fem.elastic_outputs(data, fem_elastic_step(**fem.elastic_inputs(model, data)))
    assert result.elastic_force.shape == (1, 0, 4, 3)
    assert_array_equal(result.total_force, 0)
    assert fem.batch_fields(model, data)['parameters'].shape == (1, 0, 5)


@pytest.mark.parametrize('field', ['material_id', 'parameters', 'tets', 'element_id', 'env_id', 'temperature'])
def test_incompatible_history(field):
    model, data = _case()
    bound = batch.FemBatch(data.nenv, data.dtype, **fem.batch_fields(model, data))
    result = batch.step(bound, 1 / 64)
    getattr(result.state, field).flat[0] += 1
    with pytest.raises(ValueError, match=field):
        fem.batch_outputs(model, data, result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_history_keeps_other_rows_when_one_temperature_is_nan(dtype):
    """The history step carries temperature unchanged: a NaN temperature in one row is not a changed snapshot."""
    model, clean = _case(2, dtype)
    _, data = _case(2, dtype)
    data.temperature[0, 2] = np.nan
    results = []
    for case in (clean, data):
        bound = batch.FemBatch(case.nenv, dtype, **fem.batch_fields(model, case))
        results.append(fem.batch_outputs(model, case, batch.step(bound, fem.batch_dt(case))))
    expected, updated = results
    assert np.isnan(updated.temperature[0, 2])
    for name in (*fem.STATE, 'stress', 'element_force', 'internal_force'):
        assert_array_equal(getattr(updated, name)[1], getattr(expected, name)[1], strict=True)


@pytest.mark.parametrize('value', [-1e-3, np.nan, np.inf])
def test_negative_or_nonfinite_dt_is_refused(value):
    """The elastic advance would move a node by a negative dt backward; it is refused as the history advance
    refuses it, at attach and at the step after a write. A zero dt of either sign holds the node."""
    import neuron_sim as ns
    from neuron_sim.sim import Sim
    from tests.fem.core.test_step_fem_behaviour import XML

    model, data = _case(2)
    data.dt[1, 2] = -0.
    fem.validate(model, data)
    data.dt[1, 2] = value
    with pytest.raises(ValueError, match='finite nonnegative dt'):
        fem.validate(model, data)
    with pytest.raises(ValueError, match='finite nonnegative dt'):
        Sim(XML, 2, 'reference').attach(ns.fem.Options(model, data))
    model, data = _case(2)
    sim = Sim(XML, 2, 'reference')
    sim.attach(ns.fem.Options(model, data))
    dt = sim.solver('fem').read('dt')['dt']
    dt[1, 2] = value
    sim.solver('fem').write(dt=dt)
    with pytest.raises(ValueError, match='finite nonnegative dt'):
        sim.step()
