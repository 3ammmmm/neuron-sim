"""Transport and release tangential TGS contact anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_stick",
    summary="Resident TGS stick history that transports anchors across substeps and releases them on slip.",
    reference=("StickHistory", "StickStep", "tgs_stick"),
    kernel=("build", "BINDING", "execute_ops", "emit", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("nslot", "valid.shape[2]"), ("steps", "valid.shape[1]"), ("nold", "initial_valid.shape[1]")),
)
