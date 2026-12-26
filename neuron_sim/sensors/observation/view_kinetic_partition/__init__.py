"""Set-wise rigid kinetic energy split into translation, best-fit rotation and internal motion."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_kinetic_partition",
    summary="Split each body set's kinetic energy into translational, best-fit rotational and internal parts.",
    reference=("KineticPartition", "view_kinetic_partition"),
    kernel=("build", "BINDING", "emit", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("nbody", "membership.shape[2]"), ("nset", "membership.shape[1]")),
)
