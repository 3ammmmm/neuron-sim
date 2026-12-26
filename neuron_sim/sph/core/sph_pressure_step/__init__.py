"""One masked Poly6 pressure step, with intermediate particle and pair fields."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_pressure_step",
    summary="One masked Poly6 pressure step with semi-implicit Euler on a fixed particle cloud.",
    reference=("sph_pressure_step",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
