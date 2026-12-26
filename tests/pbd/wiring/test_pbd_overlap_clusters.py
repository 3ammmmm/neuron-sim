"""pbd_overlap_clusters as an after term: two clusters sharing nodes 1 and 2, compliant per node."""

import numpy as np

from tests.pbd.wiring.test_pbd_shape_matching import REST, check_cluster, check_cluster_constants

CONSTANTS = dict(rest_position=REST, membership=np.array([[1, 1, 1, 0], [0, 1, 1, 1]], bool),
                 member_weight=np.ones((2, 4)), compliance=np.full((2, 4), 1e-3), iterations=2)


def test_pbd_overlap_clusters_term():
    check_cluster('pbd_overlap_clusters', CONSTANTS)


def test_pbd_overlap_clusters_constants():
    check_cluster_constants('pbd_overlap_clusters', CONSTANTS)
