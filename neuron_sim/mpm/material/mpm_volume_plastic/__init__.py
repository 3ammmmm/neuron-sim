"""Volumetric perfect plasticity and ordered scatter on runtime MPM stencils."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_volume_plastic",
    summary="Volumetric perfect plasticity and ordered scatter on runtime MPM stencils.",
    reference=("VolumePlasticResult", "mpm_volume_plastic"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
