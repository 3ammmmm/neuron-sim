"""Implicit PD with a frozen, possibly rectangular transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="transmission_pd",
    summary="Implicit transmission feedback with clipped forces and the post-limit momentum solve.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
