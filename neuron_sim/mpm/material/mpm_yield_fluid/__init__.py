"""Regularized Bingham stress, nodal force and heat in one MPM launch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_yield_fluid",
    summary="Regularized Bingham stress, nodal force and heat in one MPM launch.",
    reference=("YieldFluid", "mpm_yield_fluid"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
