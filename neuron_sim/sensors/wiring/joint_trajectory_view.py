"""Cubic joint positions and velocities between an earlier state and the current one: ``sim.query(...)``.

``sim.query("joint_trajectory_view", qpos0=..., qvel0=..., t0=..., time=...)``: the end state is the
simulation's ``qpos``, ``qvel`` and ``time``; the start state ``qpos0``, ``qvel0`` (state precision) and
its time ``t0`` come from the caller, and ``time`` is the instant to evaluate (scalar or per
environment). ``active`` as the operator documents it. Returns ``(qpos, qvel)``.
"""

from neuron_sim import ops


def run(sim, qpos1, qvel1, t1, device, qpos0, qvel0, t0, time, active=None):
    model = sim._model.cast(qpos1.dtype)
    return ops.run('joint_trajectory_view', model, qpos0, qvel0, qpos1, qvel1, t0, t1, time, active=active,
                   device=device)
