"""Dense batched Cholesky factorization and triangular substitution."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="chol",
    summary="Dense batched Cholesky factorization and triangular substitution of fixed-size matrices.",
    reference=("factor", "solve"),
    kernel=("build", "BINDING", "execute_ops", "emit_factor", "emit_solve"),
    static=("MIN_DIAGONAL",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
