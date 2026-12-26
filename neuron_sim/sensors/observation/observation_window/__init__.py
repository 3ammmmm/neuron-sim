"""Time integrals, means and RMS over clipped windows of observation histories."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_window",
    summary="Integrate one time window per environment over a ring of observation samples.",
    reference=("ObservationWindowResult", "observation_window"),
    kernel=("build", "ObservationWindowResult", "BINDING", "WindowData", "Layout", "emit", "prepare",
            "observation_window"),
    static=(),
    host=(),
    device_entry="observation_window",
    status="simulator",
    internal=False,
)
