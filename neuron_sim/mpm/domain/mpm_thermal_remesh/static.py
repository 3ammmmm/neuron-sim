"""Thermal transfer over a prescribed particle lineage."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'mpm_thermal_remesh',
    ('source_id', 'source_material', 'source_mass', 'source_temperature',
     'target_id', 'target_material', 'target_mass', 'from_id', 'to_id', 'fraction',
     'knot_temperature', 'specific_heat', 'reference_temperature', 'reference_enthalpy'),
    ('remaining_mass', 'remaining_enthalpy', 'received_mass', 'target_enthalpy',
     'target_temperature', 'transfer_mass', 'transfer_enthalpy', 'moved_mass', 'moved_enthalpy'),
)
