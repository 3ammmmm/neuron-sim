"""pbd_frame_alignment as an after term: the frame of face 0-1-2 is turned to point its first axis along z."""

import numpy as np
import pytest

from neuron_sim.pbd.wiring import pbd_frame_alignment
from tests.pbd.wiring.test_pbd_curve_length import check_continued, check_missing_constants
from tests.pbd.wiring.test_pbd_tet_shear import check_device

CONSTANTS = dict(nodes=np.array([[0, 1, 2]]), weights=np.tile(np.eye(3), (2, 1, 1, 1)),
                 target_frame=np.tile([[0., 0, 1], [1, 0, 0]], (2, 1, 1, 1)), locked=np.ones((2, 1, 2), bool),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_frame_alignment_term():
    check_continued('pbd_frame_alignment', CONSTANTS)


def test_pbd_frame_alignment_constants():
    check_missing_constants('pbd_frame_alignment', CONSTANTS)


@pytest.mark.simulator
def test_pbd_frame_alignment_simulator():
    check_device(pbd_frame_alignment.run, CONSTANTS)
