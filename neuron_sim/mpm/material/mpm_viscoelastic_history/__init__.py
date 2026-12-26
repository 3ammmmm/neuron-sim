"""Material-frame Maxwell viscoelastic history with node-owned MPM force reduction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_viscoelastic_history",
    summary="Standard linear solid stress with a relaxing Maxwell branch and shared spatial MPM grid forces.",
    reference=("ViscoelasticResult", "run"),
    kernel=("build", "ViscoelasticResult", "BINDING", "ParticleData", "Grid", "execute_ops", "emit", "prepare",
            "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
