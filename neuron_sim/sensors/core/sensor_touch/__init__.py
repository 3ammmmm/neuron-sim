"""Touch sensors: positive contact normal forces whose rays intersect the owning site."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_touch",
    summary="Touch sensors: sums of positive contact normal forces whose oriented rays intersect the owning site.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
