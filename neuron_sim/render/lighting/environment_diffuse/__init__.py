"""Project dynamic cubemaps onto nine real harmonics and recover diffuse light."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="environment_diffuse",
    summary="Project dynamic cubemaps onto nine real harmonics and recover diffuse light.",
    reference=("environment_diffuse",),
    kernel=("build", "BINDING", "DiffuseSpec", "bind", "emit", "environment_diffuse"),
    static=(),
    host=(),
    device_entry="environment_diffuse",
    status="simulator",
    internal=False,
)
