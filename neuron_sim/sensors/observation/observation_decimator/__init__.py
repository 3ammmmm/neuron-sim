"""Second-order per-channel observation filter with per-sample decimation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_decimator",
    summary="Filter each observation channel with a biquad and deliver one value per decimation period.",
    reference=("DecimatorResult", "run"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
