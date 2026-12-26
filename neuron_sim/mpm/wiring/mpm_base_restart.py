"""Checkpoint and restore of the elastic MPM frame: ``sim.tool('mpm_base_restart', action=...)``.

``sim.tool('mpm_base_restart', action='checkpoint', env_ids=None)`` freezes the history and inputs
the advance reads, for the environments whose ``env_id`` labels are given (all when omitted), and
returns the checkpoint. ``sim.tool('mpm_base_restart', action='restore', saved=checkpoint,
env_ids=None)`` puts the saved history back on the particles with the same ``particle_id`` in the
environments with the same ``env_id``, clears their scratch, checks the result and installs it as the
frame for the next step. ``env_ids`` are identity labels (``env_id`` values), not batch rows. Only
the frame without fibers has this checkpoint; the timestep and gravity are the model's and are not
saved.

The checkpoint covers the base frame only: identities, inputs and particle history. Fields added by
selected operators (``temperature``, ``enthalpy``, ``plastic_strain``, port and queue fields and the
rest) and the simulation time are not saved, so both actions are refused while any added field is
attached; a restore would otherwise mix old base history with the current added history. Any
transfer stencil width works (the neighbor fields are scratch and are cleared on restore). A model whose
wide step keeps its bucket order (``mpm_rebucket``) has the same checkpoint: the solver reads and writes
its per-particle fields in particle order, and the restore gives ``particle_id`` back unchanged.
"""

from neuron_sim.mpm.core import mpm_base_restart, mpm_step_state

__all__ = ['run']

ACTIONS = ('checkpoint', 'restore')


def run(sim, action, saved=None, env_ids=None):
    """Return the checkpoint (``action='checkpoint'``) or the restored frame (``action='restore'``)."""
    if action not in ACTIONS:
        raise ValueError(f'mpm_base_restart: action {action!r}; expected one of {", ".join(ACTIONS)}')
    solver = sim.solver('mpm')
    if solver.options.fibers:
        raise ValueError('mpm_base_restart: the checkpoint covers the frame without fibers')
    plan = mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype)
    added = sorted(set(solver.fields) - set(plan.shapes))
    if added:
        raise ValueError(f'mpm_base_restart: the checkpoint covers the base frame only, not the added fields '
                         f'{", ".join(added)} of the selected operators')
    values = solver.read(*plan.shapes)
    if action == 'checkpoint':
        if saved is not None:
            raise ValueError('mpm_base_restart: checkpoint takes no saved frame')
        return mpm_base_restart.project(plan, values, plan.axes, env_ids=env_ids)
    if saved is None:
        raise ValueError('mpm_base_restart: restore needs saved=<checkpoint>')
    result = mpm_base_restart.restore(plan, values, plan.axes, saved, env_ids=env_ids)
    mpm_base_restart.validate_restored(plan, result, plan.axes, saved, env_ids=env_ids)
    solver.write(**result)
    return result
