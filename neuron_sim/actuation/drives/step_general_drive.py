"""Opt in to a general drive that owns activation advancement."""

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.actuation.core.general_drive_step.static import BINDING

OPERATOR = Operator(
    name="step_general_drive",
    summary="Step extension that replaces actuation with a general drive that advances activation itself.",
    reference=(),
    kernel=(),
    static=(),
    host=("EXTENSION", "with_general_drive", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)

EXTENSION = step_extension.StepExtension(BINDING, 'replace_actuation')


def with_general_drive(model):
    """Configure after with_chambers, if used, and before allocating the batch."""
    configured = step_extension.with_extensions(model, EXTENSION)
    plan.build_plan(configured)
    return configured


def enable(sim):
    """Replace actuation on this Sim without changing its existing activation state."""
    step_extension.enable(sim, EXTENSION)
