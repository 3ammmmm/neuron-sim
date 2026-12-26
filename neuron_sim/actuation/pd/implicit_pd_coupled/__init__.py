"""Coupled implicit PD for small contact-free systems."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_coupled",
    summary="Coupled end-state PD with one clipping pass and a fresh inertia solve.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
