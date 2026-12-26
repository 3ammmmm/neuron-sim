"""``disturbance_event`` before every step: scheduled world wrenches added to ``xfrc_applied``."""

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import per_env, step_count


def entry(*, step, xpos, xquat, xipos, xfrc_applied, user, load, device,
          start, stop, body_id, local_pos, force, torque):
    """Add the events live at this step to ``xfrc_applied``; return the total, the event mask and the history.

    ``step`` is the term's step counter ``disturbance_event_step`` (steps since attach or the last reset
    of the environment): it is the step index of this step, and the result holds it plus one. Event tables are
    ``(N, ...)`` (the same in every environment) or ``(nenv, N, ...)``. ``user`` and ``load`` are the
    term's history: the user's own load and the load the term added at the previous step. The
    operator has no simulator entry, so it runs its NumPy reference on the host on every device; ``device``
    (the simulation's) is not used.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    history = ops.reference('disturbance_event', 'DisturbanceHistory')(user, load)
    index, step = step_count(step)
    total, active, history = ops.run(
        'disturbance_event', index, per_env(start, nenv, 1), per_env(stop, nenv, 1),
        per_env(body_id, nenv, 1), per_env(local_pos, nenv, 2, dtype), per_env(force, nenv, 2, dtype),
        per_env(torque, nenv, 2, dtype), xpos, xquat, xipos, xfrc_applied, history, device='reference')
    return {'xfrc_applied': total, 'active': active, 'user': history.user, 'load': history.disturbance, 'step': step}
