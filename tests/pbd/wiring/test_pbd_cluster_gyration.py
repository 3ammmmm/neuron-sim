"""pbd_cluster_gyration as an after term: the squared gyration radius of nodes 1-2-3 kept between 0.1 and 0.5."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_cluster_gyration
from tests.pbd.wiring.test_pbd_shape_matching import check_cluster, check_cluster_constants, check_device

CONSTANTS = dict(membership=np.array([[0, 1, 1, 1]], bool), lower=np.full((2, 1), .1), upper=np.full((2, 1), .5),
                 compliance=np.full((2, 1), 1e-3), iterations=2)


def test_pbd_cluster_gyration_term():
    check_cluster('pbd_cluster_gyration', CONSTANTS)


def test_pbd_cluster_gyration_constants():
    check_cluster_constants('pbd_cluster_gyration', CONSTANTS)


@pytest.mark.simulator
def test_pbd_cluster_gyration_ports():
    check_device(pbd_cluster_gyration.run, CONSTANTS)
