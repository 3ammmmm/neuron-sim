"""Joint differences from an earlier frame to the current state: ``sim.query("joint_state_delta", ...)``.

Binds the simulation's ``qpos`` as the later frame and its model's joint tables. ``qpos0`` (the earlier
``(nenv, nq)`` frame, in the state precision) and ``dt`` (time between the frames) are required;
``qvel0`` and ``env_ids`` as the operator documents them. Returns ``(delta, qvel, rebuilt_qpos)``.
"""

from neuron_sim import ops


def run(sim, qpos, device, qpos0, dt, qvel0=None, env_ids=None):
    model = sim._model.cast(qpos.dtype)
    return ops.run('joint_state_delta', model, qpos0, qpos, dt, qvel0=qvel0, env_ids=env_ids, device=device)
