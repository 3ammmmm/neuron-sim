"""Duration-weighted quantiles, median absolute deviation and outlier flags over observation rings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_window_quantiles",
    summary="Compute duration-weighted quantiles, median and MAD per channel over a recent time window.",
    reference=("WindowQuantiles", "view_window_quantiles"),
    kernel=("build", "BINDING", "WindowData", "WindowQuantiles", "Layout", "emit", "prepare", "unpack",
            "view_window_quantiles"),
    static=(),
    host=(),
    device_entry="view_window_quantiles",
    status="simulator",
    internal=False,
)
