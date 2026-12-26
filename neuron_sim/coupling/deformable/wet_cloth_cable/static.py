"""Tensor ports for wet cloth seams. Dry UVs, faces and bindings are static."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'wet_cloth_cable',
    ('cloth_position', 'cloth_velocity', 'cable_position', 'cable_velocity', 'moisture',
     'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear', 'cloth_interval', 'cable_interval',
     'stiffness', 'damping', 'enabled', 'active'),
    ('reference_metric', 'face_valid', 'internal_force', 'reference_length', 'cloth_length',
     'cable_length', 'length', 'valid', 'cloth_point', 'cable_point', 'relative_velocity',
     'cloth_point_force', 'cable_point_force', 'cloth_attachment', 'cable_force', 'cloth_force'),
)
