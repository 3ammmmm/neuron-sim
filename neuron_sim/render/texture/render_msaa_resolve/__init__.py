"""Resolve supplied linear multisample buffers in independent camera views."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_msaa_resolve",
    summary="Resolve linear multisample buffers with one masked record update per sample slot.",
    reference=("MsaaResolve", "render_msaa_resolve"),
    kernel=("build", "MsaaResolve", "ResolveSpec", "BINDING", "bind", "execute_ops", "emit", "render_msaa_resolve"),
    static=(),
    host=(),
    device_entry="render_msaa_resolve",
    status="simulator",
    internal=False,
)
