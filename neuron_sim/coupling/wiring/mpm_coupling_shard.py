"""Tool glue of ``mpm_coupling_shard``: ``sim.tool('mpm_coupling_shard', labels=..., sources=..., others=())``.

Moves environments between Sims that carry the same mpm-rigid coupling link, at completed steps
(``migrate_coupling``). ``sources`` are ``(Sim, labels)`` pairs whose environments leave; this Sim and
the ``(Sim, labels)`` pairs of ``others`` are the destinations, whose current link states give the
topology only: they may have stepped, and each is first made the template the operator takes (unbound
``boundary_node`` -1, no enabled contact, zero scratch); every other field is recovered. ``labels`` maps
``material_id`` (environment, particle), ``boundary_material_id`` and ``source_id`` (environment,
boundary) to int32 arrays for that Sim's batch.

Inside a Sim the rigid side settles every enabled boundary in the step that produced it, so a source
Sim's commit acknowledges version ``particle_version`` and the ``source_id`` of its enabled boundaries.
The Sim's step leaves the persisting contacts with ``contact_version`` naming the next interval
(``particle_version`` + 1); the operator takes a completed exchange, whose contacts carry the version they
were consumed at, so a source's ``contact_version`` is given to it one lower (a source whose contacts do not
name the next interval stays an incomplete exchange and is refused).
The recovered exchange fields are written to each destination's link state; the ``Recovery`` records
(this Sim first) are returned, their ``consumed_reaction`` for audit only. Write fresh contacts and
``contact_version`` = ``consumed_version`` + 1 (``sim.solver('coupling').write``) before the next step.
"""

import numpy as np

from neuron_sim import ops

__all__ = ['completed', 'run', 'template']


def template(data):
    """A destination batch as the operator takes it: no grid address, no enabled contact, zero scratch."""
    from neuron_sim.mpm.core.mpm_batch_state import static as batch

    cleared = {name: np.zeros_like(getattr(data, name)) for name in batch.SCRATCH}
    return data.replace(boundary_node=np.full_like(data.boundary_node, -1), enabled=np.zeros_like(data.enabled),
                        **cleared)


def completed(data):
    """A source batch as the operator takes it: the completed exchange of the Sim's last step, whose contacts
    carry the version they were consumed at (``contact_version`` one below the next interval the step named)."""
    return data.replace(contact_version=data.contact_version - 1)


def run(sim, labels, sources, others=()):
    """Return ``migrate_coupling(model, commits of sources, shards of sim and others)`` after writing them."""
    from neuron_sim.coupling.wiring.mpm_rigid_restore import view
    from neuron_sim.runtime import plan

    host = ops.locate('mpm_coupling_shard', 'host')
    sources, others = tuple(sources), tuple(others)
    targets = ((sim, labels), *others)
    model, batches = view(*(item for item, _ in targets + sources), name='mpm_coupling_shard')

    def shard(data, names):
        return host.Shard(data, names['material_id'], names['boundary_material_id'], names['source_id'])

    # a source's contacts name the next interval; the operator takes them at the version they were consumed at
    batches = (tuple(map(template, batches[:len(targets)]))
               + tuple(map(completed, batches[len(targets):])))
    shards = tuple(shard(data, names) for data, (_, names) in zip(batches, targets + sources, strict=True))
    destinations, origins = shards[:len(targets)], shards[len(targets):]
    commits = tuple(host.Commit(origin, origin.data.particle_version.copy(),
                                np.where(origin.data.enabled, origin.source_id, -1).astype(np.int32))
                    for origin in origins)
    recoveries = host.migrate_coupling(model, commits, destinations)
    names = tuple(spec.name for spec in plan.declarations(model)[0].state)
    for (item, _), recovery in zip(targets, recoveries, strict=True):
        item.solver('coupling').write(**{name: getattr(recovery.shard.data, name) for name in names})
    return recoveries
