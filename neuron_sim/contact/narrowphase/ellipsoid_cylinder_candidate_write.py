# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched support points; batched EPA face map.
"""NKI writeback of the single accepted ellipsoid–cylinder contact record."""

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_cylinder_candidate_write",
    summary="Write one ellipsoid-cylinder contact record into a single resident candidate slot.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, slots: slice, valid, dist, pos, frame):
    """Update resident candidate tables from disjoint 1/1/3/9-column record tiles."""
    slot = slots.start
    if (slot is None or not 0 <= slot < cx.fields['cand_dist'].shape[0]
            or slots.stop != slot + 1 or slots.step not in (None, 1)):
        raise ValueError('expected a one-slot candidate interval')
    for name, source, inactive in (('cand_dist', dist, CONTACT_INACTIVE_DIST),
                                   ('cand_pos', pos, 0), ('cand_frame', frame, 0)):
        target = cx.fields[name].rows(slot, 1)
        cx.issue('fill', target, target, inactive)
        for column in range(target.shape[1]):
            cx.issue('copy_if', target.cols(column), source.cols(column), valid)
