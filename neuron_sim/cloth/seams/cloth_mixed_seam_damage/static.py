"""Tensor ports for mixed-mode seam damage; no MuJoCo stages required."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_mixed_seam_damage',
    ('position', 'edges', 'coordinate', 'stiffness', 'onset', 'failure', 'damage',
     'target_angle', 'active', 'reset'),
    ('opening', 'slip', 'angle', 'equivalent', 'damage', 'failed', 'energy',
     'dissipation', 'force', 'moment', 'point_force', 'node_force', 'valid'),
)
