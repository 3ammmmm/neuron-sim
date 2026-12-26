"""Sparse factorization of the mass matrix along the kinematic tree."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="factor_m",
    summary="Tree-sparse factorization of the mass matrix in CSR storage.",
    reference=("factor", "run"),
    kernel=("build", "emit_factor", "emit", "sbuf_bytes"),
    static=("BINDING", "diagonal_addresses", "factor_levels"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
