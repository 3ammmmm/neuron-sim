"""Point Jacobians, joint-space mass matrix, gravity and velocity bias of the current state, for ``sim.query``."""

from neuron_sim.rigid.core.dynamics_query.host import dynamics_query


def run(sim, body_ids, points, *, env_ids=None):
    """One body and one world point per selected environment, in order (repeats allowed).

    ``body_ids`` is ``[N]``, ``points`` is ``[N, 3]`` in world coordinates and ``env_ids`` selects
    the ``N`` environments (all of them when None). Positions and velocities are the current ones;
    the simulation is not forwarded, stepped or changed. Returns ``DynamicsQuery`` with ``jacp`` and
    ``jacr`` ``[N, 3, nv]``, ``mass`` ``[N, nv, nv]``, ``gravity`` and ``coriolis`` ``[N, nv]``
    (``coriolis`` is the whole velocity-dependent bias, the tendon-armature bias of spatial tendons
    included). When the step uses per-environment body records (``ns.rigid.Options(body_override=...)``
    or randomized body mass, centre of mass or inertia), ``mass``, ``gravity`` and ``coriolis`` come from
    each environment's own records, as in the step. Runs on every device of the simulation; on trainium
    the simulation must sit on one core with ``envs_per_partition`` 1, otherwise this raises
    ``UnsupportedSettingError``.
    """
    return dynamics_query(sim, body_ids, points, env_ids=env_ids)
