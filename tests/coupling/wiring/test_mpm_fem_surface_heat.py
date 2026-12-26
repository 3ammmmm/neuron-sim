"""mpm_fem_surface_heat on the joined mpm-fem link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.coupling.wiring.test_fem_pbd_binding import DT
from tests.coupling.wiring.test_mpm_fem_heat_exchange import BARYCENTRIC, FACES, fem_options
from tests.coupling.wiring.test_mpm_sph_heat import CURVES, joined

SAMPLES = np.array([[0, 0]])
CONSTANTS = dict(capacity=2., faces=FACES, samples=SAMPLES, barycentric=BARYCENTRIC, area_fraction=.5,
                 conductance=2., **CURVES)


def test_mpm_fem_surface_heat():
    plain = joined(fem_options(), link=('mpm', 'fem'))
    heated = joined(fem_options(), link=('mpm', 'fem'), terms=(ops.Use('mpm_fem_surface_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_mass', 'particle_valid', 'temperature')
    solid = plain.solver('fem').read('position', 'temperature')
    mass = frame['particle_mass']
    held = solid['temperature']
    expected = ops.reference('mpm_fem_surface_heat')(
        mass, frame['temperature'], np.zeros(mass.shape, np.int32), frame['particle_valid'],
        CURVES['knot_temperature'], CURVES['specific_heat'], CURVES['reference_temperature'],
        CURVES['reference_enthalpy'], solid['position'].astype(np.float32), held.astype(np.float32),
        np.full(held.shape, 2, np.float32), FACES, SAMPLES, BARYCENTRIC, .5, 2., DT)
    assert np.any(expected.sample_heat != 0)
    assert_array_equal(heated.solver('mpm').read('temperature')['temperature'], expected.particle_temperature)
    assert_array_equal(heated.solver('fem').read('temperature')['temperature'],
                       expected.node_temperature.astype(held.dtype))


def _operator(sim, valid=None):
    """The operator on the state of ``sim``, with the MPM particles ``valid`` (by default the frame's) exchanging;
    the mass and temperature of a frame particle ``valid`` takes out are zero, as the wiring gives them (a particle
    the frame does not hold valid passes as it is)."""
    frame = sim.solver('mpm').read('particle_mass', 'particle_valid', 'temperature')
    solid = sim.solver('fem').read('position', 'temperature')
    mass = frame['particle_mass']
    valid = frame['particle_valid'] if valid is None else valid
    out = frame['particle_valid'] & ~valid
    held = solid['temperature']
    return ops.reference('mpm_fem_surface_heat')(
        np.where(out, 0, mass).astype(np.float32), np.where(out, 0, frame['temperature']).astype(np.float32),
        np.zeros(mass.shape, np.int32), valid, CURVES['knot_temperature'], CURVES['specific_heat'],
        CURVES['reference_temperature'], CURVES['reference_enthalpy'], solid['position'].astype(np.float32),
        held.astype(np.float32), np.full(held.shape, 2, np.float32), FACES, SAMPLES, BARYCENTRIC, .5, 2., DT)


def test_nan_mpm_temperature_leaves_only_that_particle_out():
    """A valid MPM particle of environment 1 with a NaN temperature (one the sample does not name) neither stops
    the batch nor the exchange of its row: it keeps its NaN, and every other particle and the FEM exchange as the
    operator gives with that particle not valid."""
    from neuron_sim.coupling.wiring import mpm_fem_surface_heat as wiring

    sim = joined(fem_options(), link=('mpm', 'fem'))
    sim.step()
    # the sample names particle 0; particle 2 of the frame is not valid
    slot = (1, 1)
    temperature = sim.solver('mpm').read('temperature')['temperature']
    temperature[slot] = np.nan
    sim.solver('mpm').write(temperature=temperature)
    valid = sim.solver('mpm').read('particle_valid')['particle_valid'].copy()
    assert valid[slot]
    valid[slot] = False
    expected = _operator(sim, valid)
    before = sim.solver('fem').read('temperature')['temperature'].copy()
    wiring.entry(sim, 'reference', **CONSTANTS)
    particle = expected.particle_temperature.copy()
    particle[slot] = np.nan
    assert_array_equal(sim.solver('mpm').read('temperature')['temperature'], particle)
    after = sim.solver('fem').read('temperature')['temperature']
    assert_array_equal(after, expected.node_temperature.astype(after.dtype))
    assert not np.array_equal(after[1], before[1])


@pytest.mark.parametrize('field', ['position', 'temperature'])
def test_diverged_fem_row_keeps_its_temperatures(field):
    """A NaN FEM position or temperature on a node of a sampled triangle in environment 1 neither stops the batch
    nor exchanges: both sides of that row keep the temperatures of the run without the term, and environment 0
    exchanges as in the run without the NaN."""
    from neuron_sim.runtime import attach

    use = ops.Use('mpm_fem_surface_heat', **CONSTANTS)
    clean = joined(fem_options(), link=('mpm', 'fem'), terms=(use,))
    held = joined(fem_options(), link=('mpm', 'fem'), terms=(use,))
    plain = joined(fem_options(), link=('mpm', 'fem'))
    for sim in (held, plain):
        value = sim.solver('fem').read(field)[field]
        value[1, FACES[0, 0]] = np.nan
        attach.write_state(sim, **attach.qualified(sim, 'fem', {field: value}))
    for sim in (clean, held, plain):
        sim.step()
    for topic in ('mpm', 'fem'):
        actual = held.solver(topic).read('temperature')['temperature']
        assert_array_equal(actual[0], clean.solver(topic).read('temperature')['temperature'][0], err_msg=topic)
        assert_array_equal(actual[1], plain.solver(topic).read('temperature')['temperature'][1], err_msg=topic)
