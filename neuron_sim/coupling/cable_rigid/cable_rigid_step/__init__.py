"""Explicit, model-local cable coupling for public float32 batches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_rigid_step",
    summary="Model-local cable step with one cable predictor and a same-frame impulse exchange with rigid bodies.",
    reference=("run",),
    kernel=("build", "BINDING"),
    static=("CONFIG", "NODES", "EDGES", "LINKS", "INPUT", "OWNERS", "LEDGER", "RIGID", "BINDING", "fields"),
    host=("EndpointBinding", "ResidentFrames", "Cable", "enable", "transact"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
