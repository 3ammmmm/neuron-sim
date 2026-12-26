"""Tensor ports and directed shared-edge topology for swelling seams."""

import numpy as np

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cloth_hygro_seam',
    ('position', 'moisture', 'fixed', 'enabled', 'released'),
    ('reference_metric', 'membrane_energy', 'face_force', 'face_valid', 'natural_angle',
     'angle', 'bending_energy', 'moment', 'seam_force', 'node_force', 'reaction', 'valid'),
)


def edge_frames(faces, seams):
    """Return ordered node triples and local edge corners for both sides."""
    if seams.ndim != 2 or seams.shape[1] != 4 or seams.dtype.kind not in 'iu':
        raise ValueError('expected integer seams (start, end, first face, second face)')
    sides = seams[:, 2:]
    if np.any(sides < 0) or np.any(sides >= len(faces)):
        raise IndexError('seam face out of bounds')
    if np.any(sides[:, 0] == sides[:, 1]) or np.any(seams[:, 0] == seams[:, 1]):
        raise ValueError('expected distinct endpoints and faces')
    triangles = faces[sides]
    matches = triangles[:, :, None, :] == seams[:, None, :2, None]
    if not np.all(matches.sum(axis=-1) == 1):
        raise ValueError('both faces must contain the shared edge exactly once')
    corners = matches.argmax(axis=-1)
    tip = 3 - corners.sum(axis=-1, keepdims=True)
    order = np.concatenate((corners, tip), axis=-1)
    return np.take_along_axis(triangles, order, axis=-1), corners
