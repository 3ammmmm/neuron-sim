"""Shared ports for nodal seam transport and wet membrane response."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    segment='cloth_seam_water',
    reads=('reference', 'position', 'faces', 'pairs', 'density', 'capacity', 'water',
           'conductance', 'dt', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear',
           'damage', 'damage_rate', 'active', 'fixed'),
    writes=('damage', 'failed', 'connected', 'flux', 'transfer', 'exchange', 'water',
            'moisture', 'stretch', 'reference_metric', 'strain', 'stress', 'energy',
            'face_force', 'node_force', 'reaction', 'valid'),
)
