"""Exchange the world coordinates of a batched external-renderer frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_basis_exchange",
    summary="Exchange the world units and axes of a batched external-renderer frame.",
    reference=("RenderBasisExchange", "render_basis_exchange"),
    kernel=("build", "BINDING", "RenderBasisExchange", "bind", "emit", "ExchangeKernel", "render_basis_exchange"),
    static=(),
    host=(),
    device_entry="render_basis_exchange",
    status="simulator",
    internal=False,
)
