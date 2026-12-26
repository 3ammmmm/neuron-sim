"""Field declarations, layout checks and pair exchange checks of the SPH step state.
"""

import numpy as np
import pytest

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.sph.core.sph_batch_state import reference as batch
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary
from neuron_sim.sph.core.sph_fluid_step.reference import sph_fluid_step
from neuron_sim.sph.boundary.sph_periodic_step.reference import sph_periodic_step
from neuron_sim.types import make_data_class

SPECS = step.fields(batch.FIELDS)
Data = make_data_class(spec.name for spec in SPECS)
LOCAL = {'pair', 'cache_pair', 'cell_particle', 'degree', 'boundary_pair', 'periodic_pair', 'wall_id'}


def initial(model, nenv=1, dtype=np.float32):
    values = {}
    for spec in SPECS:
        kind = dict(real=dtype, bool=bool, int=np.int32 if spec.name in LOCAL else np.int64)[spec.kind]
        values[spec.name] = np.full((nenv, *field_shapes(spec, model)[0]), spec.zero, kind)
    data = Data(nenv, dtype, **values)
    data.support[:] = data.dt[:] = 1
    data.valid[:] = True
    data.mass[:] = data.smoothing_length[:] = 1
    data.particle_id[:] = 2**34 + np.arange(model.nparticle)[::-1]
    data.next_id[:] = 2**34 + model.nparticle
    data.generation[:] = data.material_id[:] = 0
    data.material_params[..., 0] = 1
    step.check_layout(model, SPECS, data)
    return data


def exchange(model, data, outputs, aliases):
    writes = {aliases.get(key, key): value.copy() for key, value in outputs.items()}
    assert writes.keys() <= set(step.BINDING.writes)
    result = data.replace(**writes)
    step.check_layout(model, SPECS, result)
    return result


def fluid(model, data):
    outputs = sph_fluid_step(data.pos, data.vel, data.mass, data.valid, np.zeros(3), 1, data.support[0],
                             model.capacity, data.material_params[..., 0], data.material_params[..., 1],
                             0, data.external_force, data.dt, eos='linear')
    result = exchange(model, data, outputs, step.FLUID_NAMES)
    step.check_fluid_pairs(model, data, result)
    return result


def test_batch_declarations_and_lifetimes():
    assert step.STAGES == ()
    assert step.BINDING.segment == 'sph_step_state'
    assert set(step.BINDING.reads) == set(batch.BINDING.reads) | {'crossings', *step.INPUT}
    assert set(step.BINDING.writes) == {spec.name for spec in SPECS} - set(step.INPUT)
    assert not set(step.SCRATCH).intersection(step.BINDING.reads)
    assert not set(step.MODEL_INPUTS).intersection(step.BINDING.reads)
    assert {'boundary_pair', 'boundary_pair_valid', 'boundary_valid', 'wall_omega', 'wall_vel'} <= set(step.INPUT)
    assert {'cache_pair_valid', 'pair_valid', 'periodic_pair_valid', 'overflow', 'density', 'pressure'} <= set(
        step.SCRATCH)
    assert all(spec.tile == 'env' for spec in SPECS)
    with pytest.raises(ValueError, match='incomplete'):
        step.fields([spec for spec in batch.FIELDS if spec.name != 'pair_valid'])


@pytest.mark.parametrize('sizes', [(-1, 0), (2, -1), (True, 1), (2, 1.5), (2, 1, 1), (2, 0, 2, 1),
                                   (2, 0, 2, 0, 0, 1), (2**31, 1)])
def test_wrong_capacity(sizes):
    with pytest.raises(ValueError):
        step.Dimensions(*sizes)


@pytest.mark.parametrize('size', [0, 1])
def test_empty_and_single_without_boundary(size):
    model = step.Dimensions(size, 0)
    data = initial(model)
    data.vel[..., 0] = 2
    for turn in (1, 2):
        data = fluid(model, data)
        assert data.boundary_pair.shape == (1, 0, 2)
        assert data.reaction.shape == data.boundary_pos.shape == (1, 0, 3)
        assert data.pair_valid.shape == (1, 0)
        assert not data.overflow.any() and not data.count.any() and not data.crossings.any()
        np.testing.assert_array_equal(data.pos[..., 0], np.full((1, size), turn * 2))
        np.testing.assert_array_equal(data.density, np.full((1, size), 315 / (64 * np.pi), np.float32))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_steps_same_count_different_neighbors_and_tail(dtype):
    model = step.Dimensions(3, 2)
    data = initial(model, 129, dtype)
    data.pos[..., 0] = [0, .25, 2]
    data.vel[::2, 1, 0] = 1.5
    data.vel[128, 1, 0] = -.25
    data.pos[..., 1] = np.arange(129)[:, None]
    first = fluid(model, data)
    second = fluid(model, first)
    np.testing.assert_array_equal(first.pair[:, 0], np.tile([0, 1], (129, 1)))
    expected = np.tile([0, 1], (129, 1))
    expected[:128:2] = [1, 2]
    np.testing.assert_array_equal(second.pair[:, 0], expected)
    np.testing.assert_array_equal(second.pair[:, 1], -1)
    np.testing.assert_array_equal(second.pair_valid, np.tile([True, False], (129, 1)))
    np.testing.assert_array_equal(second.pos[:, 1, 1], np.arange(129))
    np.testing.assert_array_equal(second.particle_id, np.tile([2**34 + 2, 2**34 + 1, 2**34], (129, 1)))
    np.testing.assert_array_equal(second.cell_particle[0], [0, 1, 2])
    np.testing.assert_array_equal(first.count, 1)
    np.testing.assert_array_equal(second.count, 1)
    with pytest.raises(ValueError, match='endpoints'):
        step.check_fluid_pairs(model, first, second.replace(pair=first.pair))
    with pytest.raises(ValueError, match='endpoints'):
        step.check_fluid_pairs(model, first, second.replace(pair=np.roll(second.pair, 1, axis=0)))


def test_holes_and_bad_mass_do_not_take_slots():
    model = step.Dimensions(4, 1)
    data = initial(model)
    data.valid[0, 1] = False
    data.mass[0, 2] = 0
    data.vel[..., 0] = 1
    result = fluid(model, data)
    np.testing.assert_array_equal(result.pair, [[[0, 3]]])
    np.testing.assert_array_equal(result.cell_particle, [[0, 3, -1, -1]])
    np.testing.assert_array_equal(result.bad_mass, [[False, False, True, False]])
    np.testing.assert_array_equal(result.pos[..., 0], [[1, 0, 0, 1]])


def test_overflow_prefix_and_missing_valid_bit():
    model = step.Dimensions(3, 2)
    data = initial(model)
    result = fluid(model, data)
    np.testing.assert_array_equal(result.pair, [[[0, 1], [0, 2]]])
    assert result.count[0] == 3 and result.overflow[0]
    with pytest.raises(ValueError, match='pair_valid'):
        step.check_fluid_pairs(model, data, result.replace(pair_valid=np.array([[True, False]])))
    with pytest.raises(ValueError, match='overflow'):
        step.check_fluid_pairs(model, data, result.replace(overflow=np.array([False])))
    result.pair[0, 1] = [1, 2]
    with pytest.raises(ValueError, match='endpoints'):
        step.check_fluid_pairs(model, data, result)


def test_transpose_capacity_and_precision():
    model = step.Dimensions(3, 1)
    data = initial(model, 7)
    with pytest.raises(ValueError, match='environment'):
        data.replace(pos=data.pos.swapaxes(0, 1))
    with pytest.raises(ValueError, match='pair shape'):
        step.check_layout(model, SPECS, data.replace(pair=data.cache_pair))
    with pytest.raises(ValueError, match='particle_id'):
        step.check_layout(model, SPECS, data.replace(particle_id=data.particle_id.astype(np.int32)))


@pytest.mark.parametrize('name,value', [('particle_id', 2**34), ('generation', -1), ('next_id', 1)])
def test_invalid_identity(name, value):
    model = step.Dimensions(2, 1)
    data = initial(model)
    getattr(data, name).flat[0] = value
    with pytest.raises(ValueError, match='identity'):
        step.check_layout(model, SPECS, data)


@pytest.mark.parametrize('value', [-1., -0.5, np.nan, np.inf, -np.inf])
def test_invalid_dt(value):
    model = step.Dimensions(2, 1)
    data = initial(model, 3)
    data.dt[[0, 2]] = value
    with pytest.raises(ValueError, match=r'dt in environments \[0, 2\]'):
        step.check_layout(model, SPECS, data)
    data.dt[:] = 0
    step.check_layout(model, SPECS, data)


def batch_step(model, data):
    plan = batch.BatchLayout(data.nenv, model.nparticle, model.nparam, data.dtype)
    entry = plan.empty().replace(**{name: getattr(data, name) for name in batch.BINDING.reads})
    result, rebuild = plan.step(entry, data.support, data.skin, data.dt)
    np.testing.assert_array_equal(step.rebuild_mask(model, data), rebuild)
    outputs = {name: getattr(result, name) for name in batch.BINDING.writes}
    exchanged = exchange(model, data, dict(outputs, rebuild=rebuild), step.BATCH_NAMES)
    step.check_batch_pairs(model, data, exchanged)
    return exchanged


def test_cache_endpoints_from_another_environment():
    model = step.Dimensions(3, 1)
    data = initial(model, 2)
    data.pos[..., 0] = [[0, .25, 2], [0, 1.75, 2]]
    result = batch_step(model, data)
    with pytest.raises(ValueError, match='endpoints'):
        step.check_batch_pairs(model, data, result.replace(cache_pair=result.cache_pair[::-1]))


def test_candidate_reuse_refilters_and_keeps_build_frame():
    model = step.Dimensions(2, 0)
    data = initial(model, 2)
    data.skin[:] = .5
    data.pos[:, 1, 0] = 1.125
    data.vel[0, 1, 0] = -.1875
    first = batch_step(model, data)
    assert first.rebuild.all() and not first.cache_pair_valid.any()
    second = batch_step(model, first)
    assert not second.rebuild.any()
    np.testing.assert_array_equal(second.cache_pair_valid, [[True], [False]])
    with pytest.raises(ValueError, match='cache_pair_valid'):
        step.check_batch_pairs(model, first, second.replace(cache_pair_valid=first.cache_pair_valid))
    np.testing.assert_array_equal(second.cache_pos[:, 1, 0], [1.125, 1.125])
    np.testing.assert_array_equal(step.rebuild_mask(model, second), [True, False])


def test_swap_generation_release_claim_and_cache_pollution():
    model = step.Dimensions(2, 1)
    data = initial(model, 7)
    data.valid[3, 1] = False
    data.pos[6, :, 0] = 4
    first = batch_step(model, data)
    first.particle_id[0] = first.particle_id[0, ::-1]
    first.generation[1, 0] += 1
    first.valid[2, 1] = False
    first.valid[3, 1] = True
    first.particle_id[3, 1] = first.next_id[3]
    first.next_id[3] += 1
    first.mass[3, 1] = first.smoothing_length[3, 1] = first.material_params[3, 1, 0] = 1
    first.generation[3, 1] = first.material_id[3, 1] = 0
    first.support[4] = 2
    first.cache_pos[6] = first.cache_pos[5]
    second = batch_step(model, first)
    np.testing.assert_array_equal(second.rebuild, [True, True, True, True, True, False, True])
    np.testing.assert_array_equal(second.cache_particle_id[0], [2**34, 2**34 + 1])
    assert not second.cache_pair_valid[2, 0] and second.cache_pair_valid[3, 0]


def test_moving_boundary_refresh_and_reaction():
    model = step.Dimensions(1, 0, nboundary=2, nwall=1, nboundary_pair=1)
    data = initial(model)
    data.boundary_valid[:] = True
    data.wall_id[:] = 0
    data.boundary_mass[:] = 1
    data.boundary_pair_valid[:] = True
    data.wall_vel[..., 1] = 1
    for sample, sign in [(0, 1), (1, -1)]:
        data.boundary_pos[..., 0] = 3
        data.boundary_pos[0, sample, 0] = sign * .5
        data.boundary_pair[0, 0] = [0, sample]
        result = fluid(model, data)
        outputs = sph_boundary(data.pos, data.vel, data.mass, result.density, data.valid, data.boundary_pos,
                               data.boundary_mass, data.boundary_valid, data.wall_id, data.wall_center,
                               data.wall_vel, data.wall_omega, data.boundary_pair, data.boundary_pair_valid,
                               1, 1, 0, 1)
        data = exchange(model, result, dict(zip(step.BOUNDARY_OUTPUTS, outputs, strict=True)), {})
        assert data.density_increment[0, 0] > 0 and data.reaction[0, 0, 1] < 0
        assert sign * data.torque[0, 0, 2] < 0
        np.testing.assert_array_equal(data.reaction, -data.boundary_viscous_force)
    data.wall_id[0, 0] = 1
    with pytest.raises(ValueError, match='wall_id'):
        step.check_layout(model, SPECS, data)


def test_periodic_slots_and_crossings_are_not_grid_counts():
    model = step.Dimensions(2, 0, periodic=(True, False, False))
    data = initial(model)
    data.pos[0, 1, 0] = 3.75
    data.vel[0, 1, 0] = .5
    for expected in (.25, .75):
        output = sph_periodic_step(data.pos, data.vel, data.mass, data.valid, [0] * 3, [4] * 3,
                                   model.periodic, 1, 1, 0, data.external_force, data.dt, eos='linear',
                                   crossings=data.crossings)
        data = exchange(model, data, output, step.PERIODIC_NAMES)
        assert data.periodic_pair_valid[0, 0] and data.pos[0, 1, 0] == expected
        np.testing.assert_array_equal(data.crossings[0, 1], [1, 0, 0])
        np.testing.assert_array_equal(data.degree, [[1, 1]])
        assert step.rebuild_mask(model, data).all()
