"""Opt in to same-frame contact materials and restitution on a public Sim."""

from dataclasses import replace

from neuron_sim.contact.material.material_response_step import static as material_response_step
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import step_extension
from neuron_sim.runtime.plan import StepExtension

OPERATOR = Operator(
    name="step_contact_material",
    summary="Opt in to same-frame contact materials and restitution on a public Sim.",
    reference=(),
    kernel=(),
    static=(),
    host=("extensions", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)


def extensions(restitution_rule='mean', *, declare=True):
    """Use declare=False when a pre-step producer owns geom_material."""
    material = material_response_step.extension(restitution_rule)
    state = material.state if declare else tuple(spec for spec in material.state if spec.name != 'geom_material')
    return (replace(material, phase='material', state=state),
            StepExtension(material_response_step.RESPONSE, 'post_assembly'))


def enable(sim, geom_material, restitution_rule='mean'):
    """Bind a per-environment (ngeom, 2) table before forward or step."""
    step_extension.enable(sim, *extensions(restitution_rule), geom_material=geom_material)
