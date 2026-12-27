"""orientation_history_view on a NeuronCore: the simulator tests, each kernel launch on the device."""

import pytest

from tests.support.chip_entry import chip_only, on_chip  # noqa: F401  (on_chip: autouse)
from tests.sensors.observation.test_orientation_history_view import (  # noqa: F401
    test_dynamic_fraction, test_environment_isolation, test_fixed_endpoints, test_half_turn, test_invalid,
    test_invalid_mutation, test_isolation_mutation, test_nki_public_and_dispatch, test_random, test_signed_arc, test_stationary_extremes,
    test_tiny_rate,
)

pytestmark = pytest.mark.chip


@pytest.fixture
def launch():
    def run(program, data):
        with chip_only():
            return program.simulate(data)

    return run
