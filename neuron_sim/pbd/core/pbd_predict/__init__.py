"""Free particle prediction before PBD constraint projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_predict",
    summary="Free prediction of particle velocity and position for one step, with dynamic and fixed masks.",
    reference=("Prediction", "pbd_predict"),
    kernel=("build", "Prediction", "BINDING", "emit", "pbd_predict"),
    static=(),
    host=(),
    device_entry="pbd_predict",
    status="simulator",
    internal=False,
)
