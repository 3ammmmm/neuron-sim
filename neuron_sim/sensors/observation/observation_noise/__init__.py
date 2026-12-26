"""Observation noise, drifting bias and clipping with caller-owned samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_noise",
    summary="Perturb an observation frame with drifting bias and scaled noise, then clip each channel.",
    reference=("observation_noise",),
    kernel=("build", "BINDING", "bind", "emit", "observation_noise"),
    static=(),
    host=(),
    device_entry="observation_noise",
    status="simulator",
    internal=False,
)
