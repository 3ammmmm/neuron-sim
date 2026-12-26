"""mpm_cable_heat on the joined mpm-cable link, against the operator on the state both topics just advanced to."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cloth_pbd_heat import NENV
from tests.coupling.wiring.test_mpm_cable_exchange import GRID_SHAPE, grid, joined

TEMPERATURE = np.broadcast_to(np.array([300, 400, 350], np.float32), (NENV, 3)).copy()
KEEP = ops.Use('mpm_heat_transfer', specific_heat=2, conductance=0., boundary_power=0, fixed=False,
               fixed_temperature=0)
CONSTANTS = dict(specific_heat=2., cable_capacity=3., edges=np.array([[0, 1], [1, 2], [2, 3]]),
                 sample_edge=np.array([0, 2]), coordinate=np.array([.5, .25], np.float32),
                 length_fraction=np.array([1., .5], np.float32), resistance=.5)


@pytest.mark.simulator
def test_mpm_cable_heat():
    from neuron_sim.mpm.core.mpm_affine_transfer.reference import _stencil

    plain = joined(mpm=(KEEP,), added={'temperature': TEMPERATURE.copy()})
    heated = joined(ops.Use('mpm_cable_heat', **CONSTANTS), mpm=(KEEP,), added={'temperature': TEMPERATURE.copy()})
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'grid_position',
                                     'temperature')
    snapshot = plain.solver('cable').committed()
    temperature = plain.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    position = snapshot['position'].reshape(NENV, -1, 3)
    live = snapshot['node_id'].reshape(NENV, -1) >= 0
    origin, spacing = grid(frame)
    start, end = CONSTANTS['edges'][CONSTANTS['sample_edge']].T
    coordinate = CONSTANTS['coordinate'][None, :, None]
    points = position[:, start] + coordinate * (position[:, end] - position[:, start])
    node, weight, _, _ = _stencil(frame['particle_position'], frame['particle_valid'], origin, spacing, GRID_SHAPE)
    samples = np.ones((NENV, 2), bool)
    sample_node, sample_weight, _, _ = _stencil(points, samples, origin, spacing, GRID_SHAPE)
    per_sample = {name: np.broadcast_to(np.asarray(CONSTANTS[name], np.float32), (NENV, 2)).copy()
                  for name in ('coordinate', 'length_fraction', 'resistance')}
    expected = ops.reference('mpm_cable_heat')(
        frame['particle_mass'], np.full(frame['particle_mass'].shape, 2, np.float32), frame['temperature'],
        frame['particle_valid'], node.astype(np.int32), weight, weight > 0, GRID_SHAPE, position,
        np.where(live, 3, 0).astype(np.float32), temperature.reshape(NENV, -1), CONSTANTS['edges'],
        CONSTANTS['sample_edge'], per_sample['coordinate'], sample_node.astype(np.int32), sample_weight,
        sample_weight > 0, per_sample['length_fraction'], per_sample['resistance'], np.float32(cases.DT), samples)
    close(heated.solver('mpm').read('temperature')['temperature'], expected.particle_temperature)
    close(heated.solver('cable').read('cable_node_temperature')['cable_node_temperature'],
          expected.cable_temperature.reshape(temperature.shape))


@pytest.mark.simulator
def test_a_nan_particle_temperature_sits_out():
    """A NaN temperature on a valid particle of environment 1 keeps its value and does not spread: every other
    particle and cable temperature stays finite, the cable does not read as diverged, and the other rows exchange
    as in the run without it."""
    from tests.coupling.wiring.test_cloth_cable_coupling import call

    use = ops.Use('mpm_cable_heat', **CONSTANTS)
    clean = joined(use, mpm=(KEEP,), added={'temperature': TEMPERATURE.copy()})
    held = joined(use, mpm=(KEEP,), added={'temperature': TEMPERATURE.copy()})
    frame = held.solver('mpm').read('temperature', 'particle_valid')
    particle = int(np.flatnonzero(frame['particle_valid'][1])[0])
    value = frame['temperature'].copy()
    value[1, particle] = np.nan
    held.solver('mpm').write(temperature=value)
    call(clean, use)
    call(held, use)
    after = held.solver('mpm').read('temperature')['temperature']
    cable = held.solver('cable').read('cable_node_temperature')['cable_node_temperature']
    assert np.isnan(after[1, particle])
    assert np.isfinite(np.delete(after[1], particle)).all() and np.isfinite(cable).all()
    assert not held.solver('cable').diverged().any()
    close(after[[0, 2]], clean.solver('mpm').read('temperature')['temperature'][[0, 2]])
    close(cable[[0, 2]], clean.solver('cable').read('cable_node_temperature')['cable_node_temperature'][[0, 2]])
