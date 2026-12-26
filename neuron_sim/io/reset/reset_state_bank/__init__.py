"""Weighted reset of selected environments from a shared bank of complete initial states."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="reset_state_bank",
    summary="Draw a weighted record from a shared state bank for each requested environment and restore it.",
    reference=("BankResetResult", "StateBankResult", "reset_state_bank", "reset_from_bank"),
    kernel=("build", "BINDING", "CONDITIONAL_BINDING", "emit", "execute_ops", "emit_conditional",
            "build_conditional"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
