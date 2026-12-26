"""Binds the simulation's maximal-body population to the description of its shard partition and transfers."""

from neuron_sim.constraint.wiring import _maximal


def run(sim, groups, G=1):
    """Return the ``MaximalShardLayout`` of the population partitioned by ``groups``.

    ``groups`` is the number of shards or the environment rows of each shard, as
    ``environment_shards.build`` takes them. The population must be attached with
    ``ns.rigid.Options(maximal=...)``. Not on device ``"trainium"``, where the batch is resident.
    The transfers move the population's step ports only: a population that carries joint or sweep
    state between steps (``Joint('screw')``, ``Joint('rack')``, ``Joint('latch')``, hinge or slider
    ``params={'latch': True}``, ``Sweep(warmstart=True)``, ``Sweep(method='wake')`` or
    ``Sweep(method='breakable')``) is refused with ``NotImplementedError`` naming that state.
    """
    from neuron_sim.constraint.maximal import maximal_shard_layout, step_maximal_joint

    solver, bodies = _maximal.population(sim, 'maximal_shard_layout')
    if sim._device == 'trn':
        raise NotImplementedError('maximal_shard_layout: describes the host batch of the population; '
                                  "on device 'trainium' the batch is resident on the device")
    nbody = solver.read('xpos')['xpos'].shape[1]
    carried = step_maximal_joint._carried(nbody, bodies.joints)
    if carried:
        raise NotImplementedError(
            f"maximal_shard_layout: this population carries {', '.join(carried)} between steps (screw, rack "
            "or latch joints, hinge or slider latch, warm start, or the 'wake' or 'breakable' Sweep method); "
            "the shard transfers move only the step ports and would drop that state")
    return maximal_shard_layout.build(sim._model, sim._data, groups, G=G)
