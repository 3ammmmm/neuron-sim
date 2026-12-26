"""Camera and light world frames, grouped by their static model modes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="camlight",
    summary="Camera and light world poses, specialized by attachment mode.",
    reference=("run",),
    kernel=("build", "coefficients", "emit", "sbuf_bytes"),
    static=("BINDING", "mode_groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
