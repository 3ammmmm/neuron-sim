"""pbd_cluster_distance as an after term: the centers of nodes 0-2 and nodes 1-3 kept between 0.5 and 1 apart."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_cluster_distance
from tests.pbd.wiring.test_pbd_shape_matching import check_cluster, check_cluster_constants, check_device

CONSTANTS = dict(membership=np.array([[[1, 0, 1, 0], [0, 1, 0, 1]]], bool), lower=np.full((2, 1), .5),
                 upper=np.ones((2, 1)), compliance=np.full((2, 1), 1e-3), iterations=2)


def test_pbd_cluster_distance_term():
    check_cluster('pbd_cluster_distance', CONSTANTS)


def test_pbd_cluster_distance_constants():
    check_cluster_constants('pbd_cluster_distance', CONSTANTS)


@pytest.mark.simulator
def test_pbd_cluster_distance_ports():
    check_device(pbd_cluster_distance.run, CONSTANTS)
