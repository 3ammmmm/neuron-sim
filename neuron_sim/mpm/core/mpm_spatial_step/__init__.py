"""Bucketed MPM particle-grid transfer for one scene across the partitions of a core: the brick and bucket plan,
host re-bucketing, and the reference model of the wide step (``mpm_wide_step``)."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_spatial_step",
    summary="Brick and bucket plan, host re-bucketing and reference model of the wide MPM step's bucketed transfers.",
    reference=("local_slots", "particle_to_grid", "grid_to_particle", "run", "Step", "advance", "rebucket", "move",
               "step"),
    kernel=(),
    static=("BLOCK", "SLACK", "homes", "slot_buckets", "home_nodes", "window_nodes", "inside", "strays",
            "plan_bricks", "check_bricks", "check_order", "rebucket_instructions", "rebucket_bytes",
            "plan_rebucket"),
    host=("lattice", "stencil", "plan", "rebucket", "permute", "prepare", "arrange", "repair"),
    device_entry=None,
    status="reference",
    internal=True,
)
