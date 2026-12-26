"""Trainium: subtree momentum and the subtree sensors follow per-environment body records."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.rigid.core.test_subtree_vel_records import ATOL, RTOL, SENSED, _sim

pytestmark = pytest.mark.chip


def test_trainium_sim_follows_the_records():
    """A trainium Sim with records and subtree sensors gives the cpu Sim's subtree momentum and readings."""
    want = _sim('cpu', np.float64).read(*SENSED)
    got = _sim('trainium', np.float32).read(*SENSED)
    for name in SENSED:
        assert_allclose(got[name], want[name], rtol=RTOL, atol=ATOL, err_msg=name)
