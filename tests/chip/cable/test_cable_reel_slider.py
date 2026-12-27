"""``cable_reel_slider`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_reel_slider.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_reel_slider as simulator
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_reel = on_trainium(simulator.test_reel)
