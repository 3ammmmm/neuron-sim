"""Fixed-capacity MPM box ports with stable slot allocation and per-face flux ledgers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_open_port",
    summary="Fixed-capacity MPM box ports: exits, request-ordered spawns into free slots and per-face ledgers.",
    reference=("State", "Requests", "Flux", "Result", "run"),
    kernel=("build", "BINDING", "Flux", "Result", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
