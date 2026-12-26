"""XSPH transport using supplied undirected neighbor slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_transport_velocity",
    summary="XSPH transport velocity and position update over supplied undirected neighbor slots.",
    reference=("sph_transport_velocity",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
