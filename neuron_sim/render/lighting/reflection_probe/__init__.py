"""Box-projected local reflections from shared RGB cubemaps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="reflection_probe",
    summary="Box-projected local reflections from shared RGB cubemaps.",
    reference=("ReflectionProbe", "reflection_probe"),
    kernel=("build", "ReflectionProbe", "BINDING", "ProbeSpec", "bind", "emit", "reflection_probe"),
    static=(),
    host=(),
    device_entry="reflection_probe",
    status="simulator",
    internal=False,
)
