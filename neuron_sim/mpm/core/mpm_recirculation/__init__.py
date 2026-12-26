"""Delayed MPM box ports that recirculate leaving particles through a stable return queue."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_recirculation",
    summary="Delayed MPM box ports: map exits through paired port frames, queue them and reinject when due.",
    reference=("Ports", "Queue", "State", "Balance", "Result", "initialize", "run"),
    kernel=("build", "BINDING", "Data", "Result", "Flux", "Balance", "bind", "unpack", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
