"""Jacobians, Cartesian force application, sparse inertia products and frame transforms."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="support",
    summary="Batched Jacobians, Cartesian forces, sparse inertia products and frame transforms.",
    reference=("jac", "jac_dot", "apply_ft", "xfrc_accumulate", "mul_m", "full_m", "local_to_global"),
    kernel=(),
    static=("body_dof_mask", "mass_indices", "quaternion_dofs"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)
