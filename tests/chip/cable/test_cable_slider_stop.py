"""``cable_slider_stop`` on a NeuronCore: the simulator cases of tests/cable/supports/test_cable_slider_stop.py, with
every launch sent to the device by tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_slider_stop as simulator
from tests.cable.supports.test_cable_slider_stop import dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_stops = on_trainium(simulator.test_stops)
