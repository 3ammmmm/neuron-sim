"""In-plane Fourier heat conduction on linear cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_heat_diffusion",
    summary="One explicit Euler step of orthotropic in-plane heat conduction on cloth triangles.",
    reference=("ClothHeatDiffusion", "cloth_heat_diffusion"),
    kernel=("build", "ClothHeatDiffusion", "BINDING", "emit", "cloth_heat_diffusion"),
    static=(),
    host=(),
    device_entry="cloth_heat_diffusion",
    status="simulator",
    internal=False,
)
