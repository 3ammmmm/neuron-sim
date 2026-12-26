"""Finite elastic energy reservoirs shared by transmission axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_energy_store",
    summary="One interval of finite elastic energy stores that limit the charge and discharge of grouped axes.",
    reference=("StoreResult", "run"),
    kernel=("build", "BINDING", "StoreSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
