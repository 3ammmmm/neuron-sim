"""pbd_inertia_shape as an after term: the second moments of all nodes projected toward diag(0.5, 0.5, 0)."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_inertia_shape
from tests.pbd.wiring.test_pbd_shape_matching import check_cluster, check_cluster_constants, check_device

CONSTANTS = dict(membership=np.ones((1, 4), bool), frame=np.tile(np.eye(3), (2, 1, 1, 1)),
                 target=np.tile(np.diag([.5, .5, 0.]), (2, 1, 1, 1)), compliance=np.full((2, 1, 6), 1e-3),
                 iterations=2)


def test_pbd_inertia_shape_term():
    check_cluster('pbd_inertia_shape', CONSTANTS)


def test_pbd_inertia_shape_constants():
    check_cluster_constants('pbd_inertia_shape', CONSTANTS)


@pytest.mark.simulator
def test_pbd_inertia_shape_ports():
    check_device(pbd_inertia_shape.run, CONSTANTS)


@pytest.mark.simulator
def test_pbd_inertia_shape_ports_rigid():
    check_device(pbd_inertia_shape.run, dict(CONSTANTS, compliance=None))
