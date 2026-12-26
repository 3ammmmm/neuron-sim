"""Local SPH Data extension; no host discovery or global dispatch registration."""

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.sph.core.sph_neighbor_cache.reference import NeighborCache
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_topology_transfer.reference import TopologyCache, sph_topology_transfer
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity
from neuron_sim.types import Binding, make_data_class

MATERIAL = ('mass', 'temperature', 'smoothing_length', 'material_id', 'material_params')
STATE = ('pos', 'vel', *MATERIAL, 'particle_id', 'generation', 'valid', 'next_id')
_CACHE = tuple('cache_' + name for name in (*NeighborCache._fields, 'generation'))
_OUTPUT = ('density', 'pressure', 'force', 'pair_valid')
BINDING = Binding('sph_batch_state', STATE + _CACHE, STATE + _CACHE + _OUTPUT)
_Data = make_data_class(BINDING.writes)
_GROUPS = (
    ('real', ('nparticle', 3), 'pos vel cache_pos force', 0),
    ('real', ('nparticle',), 'mass temperature smoothing_length density pressure', 0),
    ('real', ('nparticle', 'nparam'), 'material_params', 0),
    ('int', ('nparticle',), 'particle_id generation material_id cache_particle_id cache_generation', -1),
    ('bool', ('nparticle',), 'valid cache_valid', 0),
    ('int', (), 'next_id', 0),
    ('real', (), 'cache_smoothing_length cache_skin', 0),
    ('int', ('npair', 2), 'cache_pair', -1),
    ('bool', ('npair',), 'pair_valid', 0),
)
FIELDS = tuple(FieldSpec(name, shape, kind, 'sph', name, zero=zero)
               for kind, shape, names, zero in _GROUPS for name in names.split())


class BatchLayout:
    """Fixed slots, int64 identities and int32 local pair endpoints."""

    def __init__(self, nenv, nparticle, nparam, dtype=np.float64):
        for size in (nenv, nparticle, nparam):
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
                raise ValueError('expected nonnegative integer dimensions')
        self.nenv, self.nparticle, self.nparam = map(int, (nenv, nparticle, nparam))
        self.npair = self.nparticle * (self.nparticle - 1) // 2
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64) or nparam < 2:
            raise ValueError('expected float32/64 and at least density and stiffness channels')

    def _arrays(self):
        kinds = {'real': self.dtype, 'int': np.int64, 'bool': bool}
        for spec in FIELDS:
            shape = (self.nenv, *field_shapes(spec, self)[0])
            yield spec, shape, np.int32 if spec.name == 'cache_pair' else kinds[spec.kind]

    def empty(self):
        values = {spec.name: np.full(shape, spec.zero, dtype) for spec, shape, dtype in self._arrays()}
        return _Data(self.nenv, self.dtype, **values)

    def _check(self, data):
        for spec, shape, dtype in self._arrays():
            value = getattr(data, spec.name)
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f'invalid {spec.name} shape or dtype')

    def _rows(self, env_ids):
        if env_ids is None:
            return np.arange(self.nenv)
        ids = np.asarray(env_ids)
        if ids.dtype == bool:
            if ids.shape != (self.nenv,):
                raise ValueError('expected a full-batch mask')
            return np.flatnonzero(ids)
        if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(env_ids, np.ndarray))):
            raise ValueError('expected a boolean mask or integer environment IDs')
        if np.any(ids < 0) or np.any(ids >= self.nenv):
            raise IndexError('environment out of range')
        if np.unique(ids).size != ids.size:
            raise ValueError('duplicate environment')
        return ids.astype(np.intp)

    def reset(self, data, env_ids, initial, support, skin, *, history=None):
        """Restore full-batch initial rows, never their caches. None clears selected rows.

        initial fixes slots, identities, positions, velocities and fresh material.
        Optionally recover material from a separately ordered history (e.g. data)
        by (environment, ID, generation); unmatched particles use initial values.
        Return independent Data and a full-batch rebuild mask, without advancing.
        """
        rows = self._rows(env_ids)
        if initial is None:
            initial = self.empty()
        self._check(initial)
        state = {name: getattr(initial, name)[rows] for name in STATE}
        if history is not None:
            self._check(history)
            for local, env in enumerate(rows):
                source = _slots(history, env)
                for key, dest in _slots(initial, env).items():
                    if key in source:
                        for name in MATERIAL:
                            state[name][local, dest] = getattr(history, name)[env, source[key]]
        return self._evaluate(data, rows, state, support, skin, 0, 0)

    def step(self, data, support, skin, dt, *, viscosity=0, env_ids=None):
        """Advance selected rows; diagnostics and cache refer to the step entry."""
        rows = self._rows(env_ids)
        state = {name: getattr(data, name)[rows] for name in STATE}
        return self._evaluate(data, rows, state, support, skin, dt, viscosity)

    def _evaluate(self, data, rows, state, support, skin, dt, viscosity):
        self._check(data)

        def selected(value):
            return np.broadcast_to(np.asarray(value, self.dtype), (self.nenv,))[rows]

        radius, padding, step = map(selected, (support, skin, dt))
        if not np.isfinite(step).all() or (step < 0).any():
            raise ValueError('expected finite nonnegative time steps')
        cached = [getattr(data, name)[rows] for name in _CACHE]
        previous = TopologyCache(NeighborCache(*cached[:-1]), cached[-1])
        requests = np.empty((len(rows), 0, 2), np.int64)
        result = sph_topology_transfer(**state, request=requests, request_generation=requests,
                                       request_valid=np.empty((len(rows), 0), bool), support=radius,
                                       skin=padding, cache=previous)
        cache = result['cache']
        result.update(zip(_CACHE, (*cache.neighbors, cache.generation), strict=True))
        for value in np.unique(radius):
            group = radius == value
            _, _, viscous = sph_viscosity(result['pos'][group], result['vel'][group], result['mass'][group],
                                          result['density'][group], value, viscosity, result['valid'][group],
                                          result['pair'][group], result['pair_valid'][group])
            result['force'][group] += viscous
        result['pos'], result['vel'], _ = sph_particle_step(
            result['pos'], result['vel'], result['mass'], result['force'], 0, step, result['valid'])
        changes = {}
        for name in BINDING.writes:
            changes[name] = getattr(data, name).copy()
            changes[name][rows] = result[name]
        rebuild = np.zeros(self.nenv, bool)
        rebuild[rows] = result['rebuild']
        return data.replace(**changes), rebuild


def _slots(data, env):
    slots = np.flatnonzero(data.valid[env])
    ids = data.particle_id[env, slots]
    versions = data.generation[env, slots]
    if (np.unique(ids).size != len(slots) or (ids < 0).any() or (versions < 0).any()
            or data.next_id[env] <= ids.max(initial=-1)):
        raise ValueError('expected unique active IDs below next_id and nonnegative generations')
    return dict(zip(zip(ids, versions, strict=True), slots, strict=True))
