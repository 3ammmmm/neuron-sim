# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: batched prism SAT; batched witness recovery.
"""Rebuild a height-field/mesh pair's uncompressed candidates from current poses."""

from neuron_sim.contact.hfield.hfield_convex_pair import contacts
from neuron_sim.contact.hfield.hfield_convex_route.reference import route
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_mesh_pair_slots",
    summary="Uncompressed candidate slots of one height-field/mesh pair rebuilt from current poses.",
    reference=("pair_slots",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def pair_slots(layout, pair, terrain, hull, geom_xpos, geom_xmat, cand_dist, cand_pos, cand_frame):
    """Return updated candidate buffers; geom poses have environment and geom axes."""
    ground, mesh = layout.pair_geom[pair]
    records = contacts(terrain, hull, geom_xpos[:, ground], geom_xmat[:, ground],
                       geom_xpos[:, mesh], geom_xmat[:, mesh])
    return route(layout, pair, records, cand_dist, cand_pos, cand_frame)
