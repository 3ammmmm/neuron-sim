"""mpm_pbd_heat on the joined mpm-pbd link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.coupling.wiring.test_cloth_pbd_heat import pbd_options
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid
from tests.coupling.wiring.test_mpm_sph_heat import joined

BINDINGS = np.array([[0, 2]])
WEIGHTS = np.broadcast_to(np.array([.75, .25], np.float32), (NENV, 1, 2)).copy()
CONSTANTS = dict(specific_heat=2., pbd_capacity=3., bindings=BINDINGS, weights=WEIGHTS, resistance=.5)


def test_mpm_pbd_heat():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    plain = joined(pbd_options(NENV), link=('mpm', 'pbd'))
    heated = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(ops.Use('mpm_pbd_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                     'temperature')
    pbd = plain.solver('pbd').read('position', 'fixed', 'valid', 'thermal_temperature')
    mass = frame['particle_mass']
    origin, spacing = grid(frame)
    point = (WEIGHTS[..., None] * pbd['position'][:, BINDINGS].astype(np.float32)).sum(axis=2)
    node, weight, _, _ = _stencil(frame['particle_position'], frame['particle_valid'], origin, spacing, GRID_SHAPE)
    points = np.ones((NENV, 1), bool)
    point_node, point_weight, _, _ = _stencil(point, points, origin, spacing, GRID_SHAPE)
    held = pbd['thermal_temperature']
    expected = ops.reference('mpm_pbd_heat')(
        mass, np.full(mass.shape, 2, np.float32), frame['temperature'], frame['particle_valid'],
        node.astype(np.int32), weight, weight > 0, np.asarray(GRID_SHAPE), np.full(held.shape, 3, np.float32),
        held.astype(np.float32), pbd['valid'], pbd['fixed'], BINDINGS, WEIGHTS, points,
        point_node.astype(np.int32), point_weight, point_weight > 0, np.full((NENV, 1), .5, np.float32), DT)
    assert np.any(expected.exchange != 0)
    assert_array_equal(heated.solver('mpm').read('temperature')['temperature'], expected.temperature)
    assert_array_equal(heated.solver('pbd').read('thermal_temperature')['thermal_temperature'],
                       expected.pbd_temperature.astype(held.dtype))


def test_pbd_environment_switched_off_keeps_its_temperatures():
    """PBD ``enabled`` false in environment 1: its PBD nodes are held at their temperature, as fixed ones."""
    sim = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(ops.Use('mpm_pbd_heat', **CONSTANTS),))
    enabled = np.ones(sim.nenv, bool)
    enabled[1] = False
    sim.solver('pbd').write(enabled=enabled)
    before = sim.solver('pbd').read('thermal_temperature')['thermal_temperature'].copy()
    sim.step()
    after = sim.solver('pbd').read('thermal_temperature')['thermal_temperature']
    assert_array_equal(after[1], before[1])


def _poisoned(field):
    """A Sim running mpm_pbd_heat with a NaN in environment 1: the PBD ``thermal_temperature`` or ``position`` of
    a bound node, or the MPM ``temperature`` of particle 2."""
    from neuron_sim.runtime import attach

    sim = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(ops.Use('mpm_pbd_heat', **CONSTANTS),))
    if field == 'temperature':
        value = sim.solver('mpm').read(field)[field].copy()
        value[1, 2] = np.nan
        sim.solver('mpm').write(temperature=value)
    elif field == 'thermal_temperature':
        value = sim.solver('pbd').read(field)[field].copy()
        value[1, int(BINDINGS[0, 0])] = np.nan
        sim.solver('pbd').write(thermal_temperature=value)
    else:
        value = sim.solver('pbd').read(field)[field].copy()
        value[1, int(BINDINGS[0, 0])] = np.nan
        attach.write_state(sim, pbd_position=value)
    return sim


@pytest.mark.parametrize('field', ['thermal_temperature', 'position'])
def test_diverged_pbd_row_keeps_its_temperatures(field):
    """A NaN PBD temperature or position on a bound valid node of environment 1 neither spreads into the MPM nor
    stops the batch: both temperatures of that row stay as they were, and environment 0 exchanges as in the run
    without the NaN."""
    from tests.coupling.wiring.test_cloth_cable_coupling import call

    use = ops.Use('mpm_pbd_heat', **CONSTANTS)
    clean, held = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(use,)), _poisoned(field)
    names = (('mpm', 'temperature'), ('pbd', 'thermal_temperature'))
    before = {name: held.solver(topic).read(name)[name].copy() for topic, name in names}
    call(clean, use)
    call(held, use)
    for topic, name in names:
        actual = held.solver(topic).read(name)[name]
        assert_array_equal(actual[0], clean.solver(topic).read(name)[name][0], err_msg=name)
        assert_array_equal(actual[1], before[name][1], err_msg=name)


def test_nan_mpm_temperature_does_not_spread():
    """A valid MPM particle of environment 1 with a NaN temperature keeps it and spreads it to no other particle
    nor to the PBD nodes; environment 0 exchanges as in the run without the NaN."""
    from tests.coupling.wiring.test_cloth_cable_coupling import call

    use = ops.Use('mpm_pbd_heat', **CONSTANTS)
    clean, held = joined(pbd_options(NENV), link=('mpm', 'pbd'), terms=(use,)), _poisoned('temperature')
    call(clean, use)
    call(held, use)
    particle = held.solver('mpm').read('temperature')['temperature']
    assert np.isnan(particle[1, 2])
    assert np.isfinite(np.delete(particle, 2, axis=1)).all()
    assert np.isfinite(held.solver('pbd').read('thermal_temperature')['thermal_temperature']).all()
    assert_array_equal(particle[0], clean.solver('mpm').read('temperature')['temperature'][0])
