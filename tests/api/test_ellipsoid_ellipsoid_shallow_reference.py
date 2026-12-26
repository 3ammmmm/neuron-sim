"""Shallow oblique contact is not an axial mirror tie."""

import numpy as np
import pytest

from neuron_sim.types import Option
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _compare, _rotation


def _support_offset(size, rotation, normal):
    local = size * (rotation.T @ normal)
    return rotation @ (size * local / np.linalg.norm(local))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('case', ['shallow', 'axial'])
def test_witness_frame(case, dtype):
    sizes = np.array([[.18, .09, .07], [.08, .14, .06]])
    rotations = np.tile(np.eye(3), (2, 1, 1))
    centers = np.array([[0., 0., 0.], [.254, 0., 0.]])
    if case == 'shallow':
        rotations[0] = _rotation([1, 2, 3], .35, np.float64)
        rotations[1] = _rotation([2, -1, 3], .58, np.float64)
        normal = np.array([1., .2, -.1])
        normal /= np.linalg.norm(normal)
        first = _support_offset(sizes[0], rotations[0], normal)
        second = _support_offset(sizes[1], rotations[1], -normal)
        centers[1] = first - second - 1.5e-6 * normal
    _compare(sizes.astype(dtype), centers[None].astype(dtype), rotations[None].astype(dtype),
             Option(), [1], axial=case == 'axial')
