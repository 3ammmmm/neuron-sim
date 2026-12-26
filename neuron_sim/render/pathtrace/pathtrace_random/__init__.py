"""Counter-based random numbers of the path tracer: four uniforms per (environment, pixel, sample, bounce, block)."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pathtrace_random",
    summary="Philox4x32-10 uniforms in [0, 1) per ray, addressed by seed, environment, pixel, sample, bounce and block.",
    reference=("philox", "random_uniforms"),
    kernel=("build", "emit", "execute_ops", "random_uniforms"),
    static=("BINDING", "BLOCK_CAMERA", "BLOCK_LIGHT", "BLOCK_BSDF", "M0", "M1", "W0", "W1"),
    host=(),
    device_entry="random_uniforms",
    reference_entry="random_uniforms",
    status="reference",
    internal=True,
)
