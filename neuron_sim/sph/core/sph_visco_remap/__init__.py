"""Polymer history transported through a source-to-target map, then target-cloud stress feedback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_visco_remap",
    summary="Conservative SPH remap of mass, momentum and polymer history with viscoelastic stress feedback.",
    reference=("sph_visco_remap",),
    kernel=("build", "emit", "sph_visco_remap"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="sph_visco_remap",
    status="simulator",
    internal=False,
)
