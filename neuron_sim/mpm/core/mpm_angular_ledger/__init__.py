"""Batched angular momentum accounting for affine particle-to-grid transfer."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_angular_ledger",
    summary="Angular momentum ledger for affine MPM particle-to-grid transfer, per material and in total.",
    reference=("ParticleTerms", "Balance", "Ledger", "mpm_angular_ledger"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
