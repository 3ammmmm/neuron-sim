"""surface_triangle_deformation on a NeuronCore.

The simulator kernel cases, with every launch on the core, graded against the reference with the simulator
test's own limits (tests/support/chip_launch_cloth.py).
"""

import numpy as np
import pytest

from tests.cloth.core import test_surface_triangle_deformation as kernel_cases
from tests.support.chip_launch_cloth import on_chip

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('mapping, shift', [(np.eye(3), 0), (np.eye(3), [7, -3, 9]), (2.5 * np.eye(3), 0), (np.diag([0.5, 2, 3]), 0), ([[1, 2, 0], [0, 1, -1], [0, 0, 1]], [2, -1, 3]), ([[-1, 2, 1], [3, 0, -1], [0, 1, 2]], 0)], ids=['identity', 'translation', 'uniform', 'anisotropic', 'shear', 'oblique'])
def test_kernel_affine(mapping, shift):
    with on_chip():
        kernel_cases.test_kernel_affine(mapping, shift)


@pytest.mark.parametrize('order', list(kernel_cases.permutations(range(3))))
def test_kernel_ordered_frame(order):
    with on_chip():
        kernel_cases.test_kernel_ordered_frame(order)


@pytest.mark.parametrize('line', [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 3, -2]])
def test_collapse(line):
    with on_chip():
        kernel_cases.test_collapse(line)


def test_strict_sine_threshold():
    with on_chip():
        kernel_cases.test_strict_sine_threshold()


def test_scale_independent_validity():
    with on_chip():
        kernel_cases.test_scale_independent_validity()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotations(nenv):
    with on_chip():
        kernel_cases.test_rotations(nenv)


def test_shared_faces():
    with on_chip():
        kernel_cases.test_shared_faces()
