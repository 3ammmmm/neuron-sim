"""Joint end-state feedback and one force submission, without integration.

Called by name with a model and a host batch that holds every port of ``static.fields(model)``:
``ns.ops.run("implicit_pd_step", model, data, device=...)``. On ``"cpu"`` it runs the NumPy reference
``run``; on ``"simulator"`` and ``"trainium"`` the kernel entry ``run`` launches the kernel on that batch.
The simulation step never runs this operator; the implicit PD step reuses its helpers.
"""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_step",
    summary="Fused end-velocity PD feedback and a single transmission projection, without integration.",
    reference=("run",),
    kernel=("build", "emit", "run"),
    static=("STAGES", "HISTORY", "BINDING", "orientation", "fields"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
    pattern="entry",
)
