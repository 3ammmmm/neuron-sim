"""Saves and restores the persistent implicit PD controls of a simulation by output slot.

``sim.tool('implicit_pd_restart')`` returns a snapshot of the PD targets, gains, masks and history of
every environment. ``sim.tool('implicit_pd_restart', snapshot=..., env_ids=..., src_ids=...)`` puts
the snapshot rows back (``src_ids`` rows of the snapshot into ``env_ids`` rows of the simulation; by
default the same rows, all of them) and returns the restored fields. The simulation must have
actuation attached with ``Options(implicit_pd=...)``; the state is a host batch, so a simulation on
the trainium device is refused.
"""

from neuron_sim.actuation.pd import implicit_pd_restart as restart
from neuron_sim.runtime.attach import write_state


def run(sim, device, snapshot=None, env_ids=None, src_ids=None):
    if device == 'trn':
        raise ValueError("implicit_pd_restart: device 'trainium' keeps the batch on the device; "
                         'save and restore work on a host batch (cpu or simulator)')
    missing = sorted(set(restart.STATE) - set(sim.solver('actuation').fields))
    if missing:
        raise ValueError(f'implicit_pd_restart: no implicit PD state ({", ".join(missing)}); '
                         'attach actuation with Options(implicit_pd=...)')
    if snapshot is None:
        if env_ids is not None or src_ids is not None:
            raise ValueError('implicit_pd_restart: env_ids and src_ids select rows to restore; '
                             'a snapshot holds every environment')
        return restart.save(sim._model, sim._data)
    data = restart.restore(sim._model, sim._data, snapshot, env_ids, src_ids=src_ids)
    fields = {name: getattr(data, name) for name in restart.STATE}
    write_state(sim, **fields)
    return fields
