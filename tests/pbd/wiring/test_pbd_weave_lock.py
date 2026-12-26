"""pbd_weave_lock as an after term: warp and weft along the chart axes, their angle limited to [0.2, 1.0] rad."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_shear import TRIANGLES

PLANE = np.tile([[[0., 0.], [2., 0.], [0., 1.]], [[0., 1.], [2., 0.], [2., 3.]]], (2, 1, 1, 1))
YARNS = np.tile([[1., 0.], [0., 1.]], (2, 2, 1, 1))
CONSTANTS = dict(material=PLANE, directions=YARNS, lower=np.full((2, 2), .2), upper=np.full((2, 2), 1.),
                 compliance=np.full((2, 2, 2), 1e-3), triangles=TRIANGLES, constraint_valid=np.ones((2, 2), bool),
                 iterations=2)


def test_pbd_weave_lock_term():
    check_continued('pbd_weave_lock', CONSTANTS)


def test_pbd_weave_lock_constants():
    check_missing_constants('pbd_weave_lock', CONSTANTS)
