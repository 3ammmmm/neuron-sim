"""Snapshot ports for cloth-to-rigid load exchange, without integration."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_rigid_exchange',
    ('position', 'velocity', 'count', 'faces', 'face_id', 'face_active', 'seam_id', 'seam_active',
     'xpos', 'xquat', 'body_velocity', 'omega', 'attachment_id', 'active', 'attachment_face',
     'attachment_seam', 'body', 'weights', 'local_offset', 'stiffness', 'damping'),
    ('active_id', 'point_position', 'point_velocity', 'target_position', 'target_velocity',
     'point_force', 'node_force', 'body_force', 'body_torque'),
)
