"""Implicit PD with a read-only generalized load for this frame's prediction."""

from neuron_sim.actuation.pd.implicit_pd_step import static as implicit_pd_step
from neuron_sim.types import Binding

STAGES = implicit_pd_step.STAGES
HISTORY = implicit_pd_step.HISTORY
BINDING = Binding(
    "implicit_pd_loaded_step",
    reads=(*implicit_pd_step.BINDING.reads, "qfrc_applied"),
    writes=implicit_pd_step.BINDING.writes,
)


def fields(m):
    return {**implicit_pd_step.fields(m), "qfrc_applied": ((m.nv,), m.dtype)}
