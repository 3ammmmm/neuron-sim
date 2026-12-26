"""Dynamic ports for seam vents; mesh and stitch maps are model inputs."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_seam_vent',
    ('position', 'gas', 'damage', 'permeability', 'dt', 'external_pressure', 'active'),
    ('gap', 'area', 'conductance', 'external_loss', 'volume', 'valid', 'initial_pressure',
     'flux', 'transfer', 'gas', 'pressure', 'face_force', 'node_force'),
)
