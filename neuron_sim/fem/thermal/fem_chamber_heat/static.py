"""Standalone chamber ports; faces and cavity labels are static topology."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_chamber_heat',
    ('position', 'temperature', 'capacity', 'previous_volume', 'internal_energy', 'gas_capacity',
     'gamma', 'external_pressure', 'coefficient', 'dt', 'fixed', 'insulated', 'active'),
    ('volume', 'area', 'valid', 'face_heat', 'nodal_heat', 'support_heat', 'temperature',
     'gas_heat', 'boundary_work', 'internal_energy', 'gas_temperature', 'pressure', 'pressure_diff',
     'face_force', 'node_force'),
)
