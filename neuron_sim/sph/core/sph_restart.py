"""Restart at a step boundary, without advancing the simulation.

Only STATE is persistent. Restart has no wall history: samples and wall motion
come from the next frame's producer. Supply INPUT in destination slot order,
regenerating boundary links after restore. Never archive search results.
"""

from collections.abc import Mapping

import numpy as np

from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_restart",
    summary="Save and restore persistent SPH step state at a step boundary.",
    reference=(),
    kernel=(),
    static=("PERSISTENT", "REFRESH", "INVALIDATE", "save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

PERSISTENT = step.STATE
REFRESH = step.INPUT
INVALIDATE = step.CACHE + step.SCRATCH + ('boundary_pair', 'boundary_pair_valid')


def save(model, specs, data):
    """Return independent full-batch arrays, including vacant slots and cursors."""
    step.check_layout(model, specs, data)
    return {name: getattr(data, name).copy() for name in PERSISTENT}


def _rows(nenv, env_ids):
    if env_ids is None:
        return np.arange(nenv)
    rows = np.asarray(env_ids)
    if rows.dtype == bool:
        if rows.shape != (nenv,):
            raise ValueError('expected a full-batch environment mask')
        return np.flatnonzero(rows)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise ValueError('expected integer environment IDs')
    if (rows < 0).any() or (rows >= nenv).any() or np.unique(rows).size != rows.size:
        raise ValueError('invalid or duplicate environment IDs')
    return rows.astype(np.intp)


def restore(model, specs, data, snapshot, env_ids=None, *, slots=None):
    """Return new Data; restore selected rows from the same snapshot rows.

    slots is a destination-to-source permutation of all particle slots, either
    shared (N,) or per selected row (len(rows), N) in selection order. Inputs
    other than stale boundary links retain destination values. The zero cache
    radius forces a new search even when no particles are active.
    A snapshot that is not a mapping (the bytes or Snapshot of another restart
    tool, a path) is refused with ValueError.
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError(f'sph_restart: snapshot must be the mapping returned by save, not {type(snapshot).__name__}')
    if set(snapshot) != set(PERSISTENT):
        raise ValueError('unexpected or missing SPH snapshot fields')
    rows = _rows(data.nenv, env_ids)
    if slots is not None:
        slots = np.asarray(slots)
        count = model.nparticle
        if (slots.shape not in ((count,), (rows.size, count)) or (slots.size and slots.dtype.kind not in 'iu')
                or not np.all(np.sort(slots, axis=-1) == np.arange(count))):
            raise ValueError('expected a particle slot permutation')
        slots = slots.astype(np.intp)

    defaults = {spec.name: spec.zero for spec in specs}
    values = {name: getattr(data, name).copy() for name in defaults}
    for name in PERSISTENT:
        source = snapshot[name]
        target = values[name]
        if not isinstance(source, np.ndarray) or source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f'invalid {name} shape or dtype')
        if slots is None or name == 'next_id':
            target[rows] = source[rows]
        else:
            target[rows] = source[rows[:, None], slots]
    for name in INVALIDATE:
        values[name][rows] = defaults[name]
    result = data.replace(**values)
    step.check_layout(model, specs, result)
    return result
