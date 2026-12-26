"""Tool glue of ``sph_topology_transfer``.

``sim.tool('sph_topology_transfer', request=..., request_valid=..., request_generation=...)``:
generation-checked split and merge on the current SPH state, followed by a pressure evaluation at
the new particle layout without advancing time. The support radius, skin and neighbor cache are
the SPH state's (``support``, ``skin``, ``cache_*``). ``request_generation`` ``(E, R, 2)`` gives the
versions the requests were made against; stale requests are refused. The new state is written
through ``sim.solver('sph').write`` (``pos``, ``vel``, ``mass``, ``temperature``,
``smoothing_length``, ``material_id``, ``material_params``, ``particle_id``, ``valid``, ``next_id``,
``generation``); the neighbor cache is not written (it is the step's search history: the next
step rebuilds it where particle ids or generations changed). Declared per-particle term state
follows the particles in the same write, as in the ``sph_split_merge`` tool. Returns the
operator's mapping: ``status``, the new ``cache``, ``density``, ``pressure``, ``pair_force``,
``force``, ...

The pressure evaluation pairs particles through the neighbor cache without minimum images, so the
tool raises ``NotImplementedError`` under ``Options(advance='periodic')``.
"""

from neuron_sim import ops
from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache
from neuron_sim.sph.core.sph_topology_transfer.reference import TopologyCache
from neuron_sim.sph.wiring.sph_split_merge import FIELDS, carried

__all__ = ['entry']

_CACHE = tuple('cache_' + name for name in NeighborCache._fields)


def entry(sim, request, request_valid, request_generation, split_count=2):
    """Apply versioned ``request`` to the SPH state of ``sim``, write it and return the operator's mapping."""
    solver = sim.solver('sph')
    if solver.options.advance == 'periodic':
        raise NotImplementedError("sph_topology_transfer evaluates pressures on neighbor cache pairs without "
                                  "minimum images; it is not available with Options(advance='periodic')")
    state = solver.read(*FIELDS, 'generation', 'support', 'skin', *_CACHE, 'cache_generation')
    cache = TopologyCache(NeighborCache(*(state[name] for name in _CACHE)), state['cache_generation'])
    result = ops.reference('sph_topology_transfer')(
        *(state[name] for name in FIELDS), request, request_valid, state['generation'], request_generation,
        state['support'], state['skin'], cache, split_count=split_count, eos='linear')
    terms = carried(solver, state, result, request, split_count)
    solver.write(**{name: result[name] for name in FIELDS}, generation=result['generation'], **terms)
    return result
