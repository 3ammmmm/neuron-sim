"""Runtime polynomial joint rows and ordered bilateral impulse sweeps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_polynomial_joint",
    summary="Fixed-round bilateral PGS for scalar polynomial joint relations.",
    reference=("PolynomialJointResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
