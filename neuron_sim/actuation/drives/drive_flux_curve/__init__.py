"""Independent motor windings with tabulated nonlinear flux linkage."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_flux_curve",
    summary="One flux-state step of motor windings with tabulated nonlinear flux linkage curves.",
    reference=("FluxCurveResult", "run"),
    kernel=("build", "FluxCurveResult", "BINDING", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
