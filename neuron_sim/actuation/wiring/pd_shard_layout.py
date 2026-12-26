"""Builds the per-shard implicit PD bindings of a simulation's current frame by stable environment ID.

``sim.tool('pd_shard_layout', shard_rows={key: rows, ...})`` returns ``{key: PDShard}``. The frame
inputs are the simulation's current PD inputs (transmission, velocities, applied forces and the PD
state of ``Options(implicit_pd=...)``); ``env_ids`` gives the stable identity of each row (default:
the row index). ``history`` holds ``env_ids`` and the drive history by identity; by default it is the
committed history of the same rows. ``model_version`` and ``model_valid`` tag the inverse inertia
(default: the shared model); ``record`` is the randomization record of the shards' models.
"""

import numpy as np

from neuron_sim.actuation.pd import pd_shard_layout as layout


def _current(sim, names):
    solver = sim.solver('actuation')
    declared = solver.fields
    state = [name for name in names if name in declared]
    values = solver.read(*state) if state else {}
    rest = [name for name in names if name not in declared]
    if rest:
        values.update(sim.read(*rest))
    return {name: values[name] for name in names}


def run(sim, shard_rows, env_ids=None, history=None, model_version=None, model_valid=None, record=None):
    nenv = sim._data.nenv
    model = sim._model.cast(np.dtype(sim._data.dtype))
    ids = np.arange(nenv, dtype=np.uint32) if env_ids is None else np.asarray(env_ids)
    if ids.shape != (nenv,):
        raise ValueError(f'pd_shard_layout: env_ids must give one identity per environment ({nenv})')
    inputs = _current(sim, layout.FRAME)
    inputs['model_version'] = (np.zeros(nenv, np.uint64) if model_version is None
                               else np.asarray(model_version, dtype=np.uint64))
    inputs['model_valid'] = np.zeros(nenv, bool) if model_valid is None else np.asarray(model_valid, dtype=bool)
    if history is None:
        history = {'env_ids': ids.astype(np.uint32), **_current(sim, layout.HISTORY)}
    return layout.build(model, env_ids=ids, shard_rows=shard_rows, inputs=inputs, history=history, record=record)
