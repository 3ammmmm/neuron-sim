"""Batch-local material state and static normal-row destinations."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.contact.material.contact_material_step import static as contact_material_step
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.plan import StepExtension, declarations
from neuron_sim.types import Binding, ConstraintType

STAGES = contact_material_step.STAGES
BINDING = Binding(
    'material_response_step',
    tuple(name for name in contact_material_step.BINDING.reads if name not in ('pair_override', 'enabled')),
    ('restitution', 'threshold', 'normal_velocity', 'restitution_target'),
)
RESPONSE = Binding('material_response_rows', ('normal_velocity', 'restitution_target', 'efc_active', 'efc_aref'),
                   ('efc_aref',))


def _slots(model):
    return make_contact_layout(model).ncon_max


@dataclass(frozen=True)
class MaterialResponse(StepExtension):
    restitution_rule: str = 'mean'


def extension(restitution_rule):
    """Declare material ports only. An advance cannot commit solver rows."""
    if restitution_rule not in ('min', 'max', 'mean', 'product'):
        raise ValueError(f'unknown restitution_rule: {restitution_rule!r}')
    state = (FieldSpec('geom_material', ('ngeom', 2), 'real', 'advance', 'geom_material'),
             *(FieldSpec(name, (_slots,), 'real', 'advance', name) for name in BINDING.writes))
    return MaterialResponse(BINDING, 'advance', state, restitution_rule=restitution_rule)


def rule(model):
    return next((item.restitution_rule for item in declarations(model) if isinstance(item, MaterialResponse)), None)


def destinations(model):
    def build():
        layout = make_constraint_layout(model)
        rows = np.flatnonzero(layout.efc_type >= ConstraintType.CONTACT_FRICTIONLESS)
        slots = layout.efc_id[rows]
        first = layout.contact_efc_address[slots]
        pyramid = layout.efc_type[rows] == ConstraintType.CONTACT_PYRAMIDAL
        keep = pyramid | (rows == first)
        partner = np.where(pyramid, first + ((rows - first) ^ 1), rows)
        result = rows[keep], slots[keep], partner[keep]
        for indices in result:
            indices.flags.writeable = False
        return result

    return model.cache((BINDING.segment, 'destinations'), build)
