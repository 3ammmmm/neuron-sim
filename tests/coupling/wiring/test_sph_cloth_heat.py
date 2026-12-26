"""sph_cloth_heat on the joined sph-cloth link, against the operator on the state both topics just advanced to."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from tests.cloth.wiring import case
from tests.coupling.wiring.test_sph_cloth_pressure import SAMPLES, joined

CONSTANTS = dict(heat_capacity=4., node_heat_capacity=2., resistance=.25, smoothing_length=.5, **SAMPLES)


def test_sph_cloth_heat():
    plain, heated = joined(), joined(ops.Use('sph_cloth_heat', **CONSTANTS))
    plain.step()
    heated.step()
    fluid = plain.solver('sph').read('pos', 'temperature', 'valid')
    cloth = plain.solver('cloth').read('position', 'cloth_temperature')
    held = cloth['cloth_temperature']
    expected = ops.reference('sph_cloth_heat')(
        fluid['pos'], fluid['temperature'], np.full(fluid['temperature'].shape, 4., np.float32), fluid['valid'],
        cloth['position'], held, np.full(held.shape, 2., np.float32), np.zeros(held.shape, bool),
        SAMPLES['triangles'], SAMPLES['sample_face'], SAMPLES['barycentric'], .25, .5, np.float32(case.DT),
        particle_fixed=np.zeros(fluid['temperature'].shape, bool))
    assert not np.array_equal(expected['temperature'], fluid['temperature'])
    assert_allclose(heated.solver('sph').read('temperature')['temperature'], expected['temperature'])
    assert_allclose(heated.solver('cloth').read('cloth_temperature')['cloth_temperature'],
                    expected['node_temperature'])


def test_frozen_particle_leaves_only_itself_out():
    """A valid SPH particle of environment 1 with a NaN position (one the SPH step froze) does not stop the
    exchange of its row: it keeps its temperature, and the rest of the row exchanges as the operator gives with
    that particle not valid (not as the run without the term)."""
    from neuron_sim.coupling.wiring import sph_cloth_heat as wiring

    sim = joined()
    sim.step()
    solver = sim.solver('sph')
    fluid = solver.read('pos', 'temperature', 'valid')
    slot = (1, int(np.flatnonzero(fluid['valid'][1])[-1]))
    pos = fluid['pos'].copy()
    pos[slot] = np.nan
    solver.write(pos=pos)
    cloth = sim.solver('cloth').read('position', 'cloth_temperature')
    held = cloth['cloth_temperature']
    valid = fluid['valid'].copy()
    valid[slot] = False
    expected = ops.reference('sph_cloth_heat')(
        np.where(valid[..., None], pos, 0).astype(pos.dtype), np.where(valid, fluid['temperature'], 0).astype(
            fluid['temperature'].dtype), np.full(fluid['temperature'].shape, 4., np.float32), valid,
        cloth['position'], held, np.full(held.shape, 2., np.float32), np.zeros(held.shape, bool),
        SAMPLES['triangles'], SAMPLES['sample_face'], SAMPLES['barycentric'], .25, .5, np.float32(case.DT),
        particle_fixed=np.zeros(fluid['temperature'].shape, bool))
    wiring.entry(sim, 'reference', **CONSTANTS)
    temperature = np.asarray(expected['temperature'], fluid['temperature'].dtype).copy()
    temperature[slot] = fluid['temperature'][slot]
    assert_allclose(solver.read('temperature')['temperature'], temperature)
    node = sim.solver('cloth').read('cloth_temperature')['cloth_temperature']
    assert_allclose(node, expected['node_temperature'])
    assert not np.array_equal(node[1], held[1])
