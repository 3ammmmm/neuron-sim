"""Ports between committed randomization records and geometry material tables."""

from neuron_sim.io.randomization.randomize_step.static import MATERIAL
from neuron_sim.types import Binding

STAGES = ()
TABLES = (*MATERIAL, 'geom_material')
BINDING = Binding(
    'material_override_step',
    ('env_ids', 'source_env_ids', 'current_env_ids', 'applied', 'slot_selected', 'restore', 'slot_material',
     *('source_' + name for name in MATERIAL), *TABLES),
    ('env_ids', 'geom_source', 'material_slot', 'selected', 'restore', *TABLES),
)
