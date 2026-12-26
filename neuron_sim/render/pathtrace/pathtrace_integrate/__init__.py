"""Path-tracing integrator steps: the emission term, the direct-light term and the advance to the next ray."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pathtrace_integrate",
    summary="Add emitted and direct light to path radiance with MIS, then advance paths with Russian roulette.",
    reference=("emission", "direct", "advance"),
    kernel=("build", "emit_emission", "emit_direct", "emit_advance", "emission", "direct", "advance"),
    static=("EMISSION", "DIRECT", "ADVANCE", "PathUpdate"),
    host=(),
    device_entry="advance",
    reference_entry="advance",
    entries=(("emission", "emission",
              "Add the light of the surface or background a path ray found, weighted against light sampling."),
             ("direct", "direct",
              "Add the light of one light sample through the surface response, weighted against BSDF sampling.")),
    status="reference",
    internal=True,
)
