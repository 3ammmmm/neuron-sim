"""``sim.tool('sph_topology_transfer', ...)`` against ``sph_topology_transfer`` on the same state and cache."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache
from neuron_sim.sph.core.sph_split_merge.reference import APPLIED, INVALID
from neuron_sim.sph.core.sph_topology_transfer.reference import TopologyCache
from neuron_sim.sph.wiring.sph_split_merge import FIELDS
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_split_merge import CONFIG, attached, cloud


def test_versioned_requests_and_pressure():
    sim = attached()
    cloud(sim)
    sim.step()
    solver = sim.solver('sph')
    cache_names = tuple('cache_' + name for name in NeighborCache._fields)
    before = solver.read(*FIELDS, 'generation', 'support', 'skin', *cache_names, 'cache_generation')
    ids, generation = before['particle_id'], before['generation']
    request = np.array([[[ids[0, 0], -1]], [[ids[1, 0], -1]]])
    versions = np.array([[[generation[0, 0], -1]], [[generation[1, 0] + 1, -1]]])
    request_valid = np.ones((2, 1), bool)
    cache = TopologyCache(NeighborCache(*(before[name] for name in cache_names)), before['cache_generation'])
    expected = ops.reference('sph_topology_transfer')(
        *(before[name] for name in FIELDS), request, request_valid, generation, versions,
        before['support'], before['skin'], cache, eos='linear')
    result = sim.tool('sph_topology_transfer', request=request, request_valid=request_valid,
                      request_generation=versions)
    assert_array_equal(result['status'], [[APPLIED], [INVALID]])
    for name in ('status', 'density', 'pressure', 'force', 'pair_force'):
        assert_array_equal(result[name], expected[name])
    after = solver.read(*FIELDS, 'generation')
    for name in (*FIELDS, 'generation'):
        assert_array_equal(after[name], expected[name])
    sim.step()


def test_enthalpy_follows_the_split():
    """A split product carries half the parent's enthalpy, so its temperature stays the parent's."""
    sim = ns.Sim(XML, 2, device='reference', dtype=np.float64)
    sim.attach(ns.sph.Options(CONFIG, ns.sph.state(CONFIG, 2, np.float64),
                              enthalpy=np.broadcast_to([10., 20., 30., 0.], (2, 4)).copy()))
    cloud(sim)
    sim.step()
    solver = sim.solver('sph')
    before = solver.read('particle_id', 'generation', 'enthalpy')
    ids, generation = before['particle_id'], before['generation']
    request = np.array([[[ids[0, 0], -1]], [[ids[1, 0], -1]]])
    versions = np.array([[[generation[0, 0], -1]], [[generation[1, 0], -1]]])
    result = sim.tool('sph_topology_transfer', request=request, request_valid=np.ones((2, 1), bool),
                      request_generation=versions)
    assert_array_equal(result['status'], [[APPLIED], [APPLIED]])
    after = solver.read('enthalpy', 'valid')
    assert_array_equal(after['valid'], True)
    assert_array_equal(after['enthalpy'], [[5., 20., 30., 5.]] * 2)
