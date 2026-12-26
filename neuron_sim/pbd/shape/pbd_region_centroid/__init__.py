"""Batched compliant constraints on mass-weighted particle centroids."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_region_centroid",
    summary="Resident Jacobi projections for runtime particle regions.",
    reference=("RegionCentroid", "pbd_region_centroid"),
    kernel=("build", "BINDING", "emit", "pack_inputs"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
