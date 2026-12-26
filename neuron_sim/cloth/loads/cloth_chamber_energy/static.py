"""Tensor ports for cloth chamber thermodynamics; topology is model-only."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_chamber_energy',
    ('previous_position', 'position', 'gas', 'energy', 'heat', 'conductance', 'dt',
     'external_pressure', 'external_temperature', 'active'),
    ('previous_volume', 'volume', 'valid', 'work', 'initial_pressure', 'flux', 'transfer',
     'energy_transfer', 'gas', 'energy', 'pressure', 'temperature', 'face_force', 'node_force'),
)
