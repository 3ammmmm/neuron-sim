"""Tool glue of ``mpm_rigid_restore``: ``sim.tool('mpm_rigid_restore', source=..., env_ids=None)``.

Restores the committed MPM-rigid exchange state of the environments ``env_ids`` (environment IDs;
default all of this Sim) from the Sim ``source`` into this Sim, by stable particle, group, body and
boundary identity. Both Sims carry the mpm-rigid coupling link; a ``source`` that is not a Sim (a file, the
arrays or bytes of a restart tool) is refused with ``ValueError``. The restored exchange fields are
written to this Sim's link state and returned by name. As the operator says, even a matching
boundary needs a fresh contact: write the contacts and a ``contact_version`` one past the restored
``particle_version`` (``sim.solver('coupling').write``) before the next step.

The mpm-rigid link declares the exchange fields of ``mpm_rigid_ports`` together with its own; the
restore validates a model that declares the exchange alone. :func:`view` gives that model, built from
a Sim's model, and one batch per Sim holding that Sim's current exchange fields.
"""

import dataclasses

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined

__all__ = ['run', 'view']


def _solver(sim, name):
    solver = sim.solver('coupling')
    if solver.pair != ('mpm', 'rigid'):
        raise ValueError(f'{name} needs the mpm-rigid coupling link; attached: {_joined.attached(solver)}')
    return solver


def view(sim, *others, name='mpm_rigid_restore'):
    """Return ``(model, batches)``: the exchange-only model of ``sim`` and a batch per Sim (``sim`` first)."""
    from neuron_sim.runtime import launcher, plan, step_extension
    from neuron_sim.types import Data

    ports = ops.locate('mpm_rigid_ports', 'host')
    stat = {key: value for key, value in sim._model.stat.items() if key != plan.EXTENSION_KEY}
    base = dataclasses.replace(sim._model, stat=stat)
    model = step_extension.with_extensions(base, ports.build(base))
    names = tuple(spec.name for spec in plan.declarations(model)[0].state)
    batches = []
    for item in (sim, *others):
        state = _solver(item, name).read(*names)
        batches.append(launcher.bind_batch(model, Data(item._data.nenv, item._data.dtype), **state))
    return model, tuple(batches)


def run(sim, source, env_ids=None):
    """Return the exchange fields of ``restore(source, sim)`` after writing them to the link state of ``sim``."""
    from neuron_sim.runtime import plan
    from neuron_sim.sim import Sim

    if not isinstance(source, Sim):
        raise ValueError('mpm_rigid_restore: source must be the Sim to restore from (with the mpm-rigid link), not '
                         f'{type(source).__name__}; the exchange state is restored from a live Sim, not a file')
    source_model, (before,) = view(source)
    model, (target,) = view(sim)
    restored = ops.locate('mpm_rigid_restore', 'host').restore(source_model, before, model, target, env_ids=env_ids)
    fields = {spec.name: getattr(restored, spec.name) for spec in plan.declarations(model)[0].state}
    sim.solver('coupling').write(**fields)
    return fields
