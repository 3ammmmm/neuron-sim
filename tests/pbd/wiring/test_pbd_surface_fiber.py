"""pbd_surface_fiber as an after term: x fibers on faces 0-1-2 and 2-1-3 whose charts are half their size."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_shear import TRIANGLES

HALF = np.tile([[[0., 0.], [1., 0.], [0., .5]], [[0., .5], [1., 0.], [1., 1.5]]], (2, 1, 1, 1))
CONSTANTS = dict(material=HALF, direction=np.tile([1., 0.], (2, 2, 1)), compliance=np.full((2, 2), 1e-3),
                 triangles=TRIANGLES, constraint_valid=np.ones((2, 2), bool), iterations=2)


def test_pbd_surface_fiber_term():
    check_continued('pbd_surface_fiber', CONSTANTS)


def test_pbd_surface_fiber_constants():
    check_missing_constants('pbd_surface_fiber', CONSTANTS)
