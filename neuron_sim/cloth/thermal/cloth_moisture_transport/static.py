"""Tensor ports for one explicit cloth moisture step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_moisture_transport',
    ('reference', 'position', 'faces', 'water', 'capacity', 'dry_mass', 'conductance', 'dt',
     'supply', 'drain', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear', 'fixed', 'enabled',
     'current_faces', 'face_id', 'boundary'),
    ('transfer', 'water', 'absorbed', 'released', 'unused_supply', 'unmet_drain', 'moisture',
     'stretch', 'reference_metric', 'strain', 'stress', 'energy', 'face_force', 'node_force', 'reaction', 'valid'),
)
