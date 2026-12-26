"""Conservative periodic SPH resampling onto new samples, with the next-frame neighborhood."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_periodic_remap",
    summary="Transfer SPH particle mass and momentum onto new samples in a periodic box and rebuild neighbors.",
    reference=("sph_periodic_remap", "run"),
    kernel=("build", "emit", "pack", "execute", "sph_periodic_remap", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="sph_periodic_remap",
    status="simulator",
    internal=False,
)
