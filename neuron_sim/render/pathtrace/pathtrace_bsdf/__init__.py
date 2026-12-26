"""Surface scattering of the path tracer: diffuse, GGX glossy and metal, smooth and rough glass; evaluate, sample."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pathtrace_bsdf",
    summary="Per-ray surface scattering (Lambert diffuse, GGX glossy and metal, smooth and rough glass).",
    reference=("evaluate", "sample"),
    kernel=("build", "emit_evaluate", "emit_sample", "evaluate", "sample"),
    static=("EVALUATE", "SAMPLE", "ALPHA_MIN", "BsdfValue", "BsdfSample"),
    host=(),
    device_entry="sample",
    status="reference",
    internal=True,
    reference_entry="sample",
    entries=(("evaluate", "evaluate",
              "Evaluate the scattered radiance factor f |cos| and the sampling pdf for a given pair of directions."),),
)
