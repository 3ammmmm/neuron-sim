"""Fixed-sweep TGS for polynomial equalities between scalar joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_polynomial_joint",
    summary="Fixed-sweep TGS impulses for polynomial equalities between pairs of scalar joints.",
    reference=("PolynomialJointTrace", "tgs_polynomial_joint"),
    kernel=("build", "BINDING", "PolynomialJointTrace", "emit", "tgs_polynomial_joint"),
    static=(),
    host=(),
    device_entry="tgs_polynomial_joint",
    status="simulator",
    internal=False,
)
