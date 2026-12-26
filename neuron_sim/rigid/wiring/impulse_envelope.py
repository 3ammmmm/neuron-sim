"""``impulse_envelope`` before every step: step-averaged forces that deliver scheduled impulses."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import applied, per_env


def step_scale(step_start, step_stop, timestep):
    """Per environment, the width ``step_stop - step_start`` of a step in the Sim dtype over its timestep, float64.

    The step applies a load for ``timestep`` (in the Sim dtype); the operator divides each impulse share by the
    width. Their ratio is 1 while the time is exactly representable around the step.

    Raises
    ------
    ValueError
        The time of an environment is so large that a timestep no longer advances it in the Sim dtype.
    """
    step_start, step_stop = np.asarray(step_start), np.asarray(step_stop)
    dtype = step_start.dtype
    width = step_stop - step_start
    stuck = ~(width > 0)
    if stuck.any():
        env = int(np.flatnonzero(stuck)[0])
        raise ValueError(f'impulse_envelope: environment {env} is at time {step_start[env]:g}, where a timestep of '
                         f'{float(timestep):g} no longer advances the time in {dtype}; use a float64 Sim or reset '
                         'the environment')
    return width.astype(np.float64) / np.float64(dtype.type(timestep))


def entry(*, time, opt, xpos, xquat, xipos, xfrc_applied, end, fraction, cancelled, missed, load, device,
          start, stop, body_id, impulse, local_pos, knots, heights):
    """Replace the term's previous load in ``xfrc_applied`` with this step's; return the total and the history.

    The step is ``[time, time + timestep)``. ``start`` and ``stop`` are absolute times. Tables are
    ``(N, ...)`` (the same in every environment) or ``(nenv, N, ...)``. ``end``, ``fraction``,
    ``cancelled`` and ``missed`` are the operator's history; ``load`` is the term's previous load. The
    result also holds the cumulative ``used`` and the ``remaining`` impulse of every event. The operator has no
    simulator entry, so it runs its NumPy reference on the host on every device; ``device`` (the simulation's) is
    not used.

    The step bounds are in the Sim dtype, so they match the time the step stores. Late in a long float32 run
    ``time + timestep - time`` is not the timestep (time is quantized): the operator spreads the step's share of
    each impulse over that width, while the step applies the load for one timestep, so the load is rescaled by
    ``width / timestep`` (:func:`step_scale`) and each step delivers its share of the impulse exactly. A time
    so large that a timestep no longer advances it is refused.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    history = ops.reference('impulse_envelope', 'ImpulseHistory')(end, fraction, cancelled, missed)
    step_stop = time + dtype.type(opt.timestep)
    scale = step_scale(time, step_stop, opt.timestep)
    result = ops.run(
        'impulse_envelope', time, step_stop, per_env(start, nenv, 1, dtype),
        per_env(stop, nenv, 1, dtype), per_env(body_id, nenv, 1), per_env(impulse, nenv, 2, dtype),
        per_env(local_pos, nenv, 2, dtype), per_env(knots, nenv, 2, dtype), per_env(heights, nenv, 2, dtype),
        xpos, xquat, xipos, history, device='reference')
    step_load = (np.asarray(result.xfrc_applied, np.float64) * scale[:, None, None]).astype(dtype)
    total, load = applied(xfrc_applied, load, step_load)
    return {'xfrc_applied': total, 'load': load, 'end': result.history.end, 'fraction': result.history.fraction,
            'cancelled': result.history.cancelled, 'missed': result.history.missed, 'used': result.used,
            'remaining': result.remaining}
