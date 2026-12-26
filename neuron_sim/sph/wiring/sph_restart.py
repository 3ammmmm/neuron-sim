"""Tool glue of ``sph_restart``: ``sim.tool('sph_restart')`` saves, ``sim.tool('sph_restart', snapshot=...)`` restores.

Without ``snapshot`` the tool returns the persistent SPH state of the whole batch (the fields of
``sph_restart.PERSISTENT``, independent arrays) at the current step boundary, together with every
declared term state field (``concentration`` and its ledgers, ``component_mass``, ``enthalpy``,
``conformation``, ``history_material``, ``wall_temperature``, ``wall_inventory``, the ``source_``
fields, ``inlet_budget``, ``inlet_cursor``, the ``frame_`` fields, ...; ``boundary_normal`` is an
input and is not saved). With ``snapshot`` (a mapping returned earlier with the same declared
state) it restores the selected environments (``env_ids``, default all) from the same rows of the
snapshot, optionally through a slot permutation ``slots`` that also reorders the per-particle term
fields (``PER_PARTICLE``), and writes the result: the persistent fields, the term fields and the
cleared boundary links through ``sim.solver('sph').write``, and the cleared cache radius as
declared state, so the next step searches neighbors anew. It returns the restored persistent and
term fields. Boundary samples, ``boundary_normal`` and wall motion are inputs: write them for the
next frame after a restore.
"""

from collections.abc import Mapping

import numpy as np

from neuron_sim.runtime.attach import write_state
from neuron_sim.sph.core import sph_restart
from neuron_sim.sph.core.step_sph import host as step_sph

__all__ = ['PER_PARTICLE', 'entry']

_LINKS = ('boundary_pair', 'boundary_pair_valid')
# Declared term state with one row per particle slot (permuted with ``slots``).
PER_PARTICLE = ('concentration', 'cumulative_heat', 'cumulative_exchange', 'component_mass', 'enthalpy',
                'principal', 'rotation', 'conformation', 'history_material')
# Declared fields that are inputs, like the boundary samples: neither saved nor restored.
_INPUTS = ('boundary_normal',)


def _term_names(solver):
    return tuple(name for name in solver._terms if name not in _INPUTS)


def entry(sim, snapshot=None, env_ids=None, slots=None):
    """Save (no ``snapshot``) or restore (``snapshot`` given) the persistent SPH and term state of ``sim``."""
    solver = sim.solver('sph')
    config = solver.options.config
    data = step_sph.read_state(sim)
    terms = _term_names(solver)
    if snapshot is None:
        if env_ids is not None or slots is not None:
            raise ValueError('sph_restart: env_ids and slots select what a restore replaces; give snapshot')
        saved = sph_restart.save(config, step_sph._SPECS, data)
        saved.update(solver.read(*terms) if terms else {})
        return saved
    if not isinstance(snapshot, Mapping):
        raise ValueError(f'sph_restart: snapshot must be the mapping returned by save (or np.load of it), not '
                         f'{type(snapshot).__name__}')
    expected = {*sph_restart.PERSISTENT, *terms}
    if set(snapshot) != expected:
        missing, unexpected = sorted(expected - set(snapshot)), sorted(set(snapshot) - expected)
        raise ValueError(f'sph_restart: snapshot fields differ from the attached state: missing {missing}, '
                         f'unexpected {unexpected}')
    persistent = {name: snapshot[name] for name in sph_restart.PERSISTENT}
    restored = sph_restart.restore(config, step_sph._SPECS, data, persistent, env_ids, slots=slots)
    rows = sph_restart._rows(data.nenv, env_ids)
    order = None if slots is None else np.asarray(slots).astype(np.intp)
    values = solver.read(*terms) if terms else {}
    for name, target in values.items():
        source = snapshot[name]
        if not isinstance(source, np.ndarray) or source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f'sph_restart: invalid {name} shape or dtype')
        if order is None or name not in PER_PARTICLE:
            target[rows] = source[rows]
        else:
            target[rows] = source[rows[:, None], order]
    values.update({name: getattr(restored, name) for name in (*sph_restart.PERSISTENT, *_LINKS)})
    solver.write(**values)
    write_state(sim, sph_cache_smoothing_length=restored.cache_smoothing_length)
    return {name: values[name].copy() for name in (*sph_restart.PERSISTENT, *terms)}
