"""Specular environment lighting from a shared prefiltered cubemap."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_env_specular",
    summary="Specular environment lighting from a shared prefiltered cubemap.",
    reference=("EnvSpecular", "render_env_specular"),
    kernel=("build", "BINDING", "EnvSpecular", "bind", "emit", "render_env_specular"),
    static=(),
    host=(),
    device_entry="render_env_specular",
    status="simulator",
    internal=False,
)
