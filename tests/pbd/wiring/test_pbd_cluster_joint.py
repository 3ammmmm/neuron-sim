"""pbd_cluster_joint as an after term: clusters 0-1-2 and 1-2-3 joined at their mass centers, axes along z."""

import numpy as np

from tests.pbd.wiring.test_pbd_shape_matching import REST, check_cluster, check_cluster_constants

CONSTANTS = dict(rest_position=REST, membership=np.array([[1, 1, 1, 0], [0, 1, 1, 1]], bool),
                 local_anchor=np.zeros((2, 2, 3)), reference_direction=np.tile([0., 0., 1.], (2, 2, 1)),
                 compliance=np.full((2, 2), 1e-3), iterations=2)


def test_pbd_cluster_joint_term():
    check_cluster('pbd_cluster_joint', CONSTANTS)


def test_pbd_cluster_joint_constants():
    check_cluster_constants('pbd_cluster_joint', CONSTANTS)
