# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: resident tile reduction.
"""Force-only NKI reduction. Lower the caller's stream with execute_ops."""

from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.contact.slots.sensor_contact_match.kernel import _slot_row, execute_ops

__all__ = ('emit', 'execute_ops')


def emit(cx, selected, flip, contact_frame, contact_force):
    """Borrow [S,K] 0/1 masks, [K,9] frames and [K,6] wrenches; return owned [S,3]."""
    sensors, count = selected.shape
    if flip.shape != selected.shape or contact_frame.shape != (count, 9) or contact_force.shape != (count, 6):
        raise ValueError('expected selected/flip[S,K], contact_frame[K,9], contact_force[K,6]')
    result = cx.temp(sensors, 3)
    if not sensors or not count:
        if sensors:
            cx.issue('fill', result, result, 0.)
        return result

    world = _math.emit_mat_t_vec(cx, contact_frame, contact_force.cols(0, 3))
    sign = cx.temp(sensors, count)
    cx.issue('scale', sign, flip, -2.)
    cx.issue('offset', sign, sign, 1.)
    for axis in range(3):
        component = _slot_row(cx, world.cols(axis))
        directed = cx.binary('mul_rows', sign, component)
        cx.release(component)
        kept = cx.select(selected, directed, 0.)
        cx.release(directed)
        cx.issue('sum_cols', result.cols(axis), kept)
        cx.release(kept)
    cx.release(sign)
    cx.release(world)
    return result
