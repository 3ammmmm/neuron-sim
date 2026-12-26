"""Anisotropic SPH heat conduction through per-particle material frames on neighbor slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_tensor_conduction",
    summary="Conservative SPH heat exchange with directional conductivity tensors on neighbor slots.",
    reference=("sph_tensor_conduction",),
    kernel=("build", "BINDING", "emit", "sph_tensor_conduction"),
    static=(),
    host=(),
    device_entry="sph_tensor_conduction",
    status="simulator",
    internal=False,
)
