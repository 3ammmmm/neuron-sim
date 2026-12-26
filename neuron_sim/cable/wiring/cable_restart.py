"""Export the committed cable step state, or restore a saved one into the next frame."""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import attach


def run(sim, saved=None, env_ids=None):
    """Without ``saved``: the inputs of the next step from the committed snapshot (``export``).

    With ``saved``: ``restore`` it onto the committed snapshot for all or the given environments (index
    vector or boolean mask), bind the result as the next frame with ``Solver.write(target=...)`` and mark
    the restored environments as reset, so the coming step starts from the saved state instead of
    carrying the committed one over. Like ``write``, it is called after a step and before the next one.
    Returns the restored snapshot.
    """
    restart = ops.locate('cable_restart', 'static')
    solver = sim.solver('cable')
    if saved is None:
        if env_ids is not None:
            raise ValueError('cable_restart: env_ids selects environments to restore; export takes none')
        return restart.export(sim._model, solver.committed())
    result = restart.restore(sim._model, saved, solver.committed(), env_ids)
    solver.write(target=result)
    rows = np.ones(len(result['arc']), bool)
    if env_ids is not None:
        selection = np.asarray(env_ids)
        rows = selection.copy() if selection.dtype == bool else np.isin(np.arange(rows.size), selection)
    name = attach.field(sim, 'cable', 'masks')
    masks = sim.read(name)[name] if sim._adapter else getattr(sim._data, name).copy()
    masks[rows, ..., 1] = 1
    fields = {name: masks}
    if sim._adapter:
        # On Trainium the resident handoff carries the payout length of a cable whose identities and arcs
        # did not change from the committed diagnostics (column 9) into the next frame's controls. A
        # restored cable always keeps them, so the saved length has to be in that history as well.
        name = attach.field(sim, 'cable', 'diagnostics')
        diagnostics = sim.read(name)[name]
        diagnostics[rows, :, :-1, 9] = result['length'][rows]
        fields[name] = diagnostics
    attach.write_state(sim, **fields)
    return result
