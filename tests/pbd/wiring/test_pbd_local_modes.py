"""pbd_local_modes as an after term: one cluster of all nodes with one stretch mode along x, bounded to 10 percent."""

import numpy as np

from tests.pbd.wiring.test_pbd_shape_matching import REST, check_cluster, check_cluster_constants

STRETCH = np.zeros((1, 1, 4, 3))
STRETCH[0, 0, :, 0] = REST[0, :, 0] - REST[0, :, 0].mean()
CONSTANTS = dict(rest_position=REST, membership=np.ones((1, 4), bool), modes=STRETCH,
                 limits=np.array([[[-.1, .1]]]), member_weight=np.ones((1, 4)), compliance=np.full((2, 4), 1e-3))


def test_pbd_local_modes_term():
    check_cluster('pbd_local_modes', CONSTANTS)


def test_pbd_local_modes_constants():
    check_cluster_constants('pbd_local_modes', CONSTANTS)
