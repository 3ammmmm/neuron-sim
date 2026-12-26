"""Joint XPBD projection of regional central second moments of particle clusters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_inertia_shape",
    summary="Compliant projection of regional mass-normalized second moments toward target tensors in material frames.",
    reference=("InertiaShape", "pbd_inertia_shape"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
