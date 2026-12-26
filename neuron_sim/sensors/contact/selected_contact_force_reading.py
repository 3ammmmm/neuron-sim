# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: resident selected record.
"""Write a selected contact's force, normal and first tangent into sensordata."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="selected_contact_force_reading",
    summary="Write the force, normal and first tangent of one selected contact into sensordata.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)


def emit(cx, force, axes, valid, reversed_order, address):
    """Read disjoint caller-owned float32 tiles; masks are per-lane 0/1 scalars."""
    if force.shape != (1, 3) or axes.shape != (2, 3) or valid.shape != (1, 1) or reversed_order.shape != (1, 1):
        raise ValueError('expected force[1,3], axes[2,3] and scalar validity/order flags')
    record = cx.fields['sensordata'].rows(address, 9)
    cx.issue('fill', record, record, 0.)
    for component in range(9):
        value = (force if component < 3 else axes.rows(component // 3 - 1, 1)).cols(component % 3)
        if component >= 2:
            flipped = cx.binary('neg', value)
            oriented = cx.select(reversed_order, flipped, value)
            cx.release(flipped)
            cx.issue('copy_if', record.rows(component, 1), oriented, valid)
            cx.release(oriented)
        else:
            cx.issue('copy_if', record.rows(component, 1), value, valid)
