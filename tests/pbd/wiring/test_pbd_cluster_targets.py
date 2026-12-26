"""pbd_cluster_targets as an after term: one cluster of all nodes, material points at nodes 1 and 3 sent to targets."""

import numpy as np

from tests.pbd.wiring.test_pbd_shape_matching import check_cluster, check_cluster_constants

BARYCENTRIC = np.zeros((2, 1, 2, 4))
BARYCENTRIC[:, 0, 0, 1] = BARYCENTRIC[:, 0, 1, 3] = 1
CONSTANTS = dict(membership=np.ones((2, 1, 4), bool), barycentric=BARYCENTRIC,
                 target=np.tile([[3., 0., 0.], [2., 4., 0.]], (2, 1, 1, 1)), weights=np.ones((2, 1, 2)),
                 compliance=np.full((2, 1, 2), 1e-3), target_valid=np.ones((2, 1, 2), bool), iterations=2)


def test_pbd_cluster_targets_term():
    check_cluster('pbd_cluster_targets', CONSTANTS)


def test_pbd_cluster_targets_constants():
    check_cluster_constants('pbd_cluster_targets', CONSTANTS)
