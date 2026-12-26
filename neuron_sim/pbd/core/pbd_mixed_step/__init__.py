"""One resident PBD step with ordered distance, volume and bending sweeps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_mixed_step",
    summary="One PBD step with ordered distance, signed volume and cosine bending sweeps.",
    reference=("MixedStep", "pbd_mixed_step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
