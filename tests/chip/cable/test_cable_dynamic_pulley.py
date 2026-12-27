"""``cable_dynamic_pulley`` on a NeuronCore: the simulator cases of
tests/cable/supports/test_cable_dynamic_pulley.py, with every launch sent to the device by
tests/support/chip_replay_cable.py."""

import pytest

from tests.cable.supports import test_cable_dynamic_pulley as simulator
from tests.cable.supports.test_cable_dynamic_pulley import advance, dtype  # noqa: F401
from tests.support.chip_replay_cable import on_trainium, only, trainium  # noqa: F401

pytestmark = pytest.mark.chip

test_kernel_balance = only(on_trainium(simulator.test_kernel_balance), 'advance', 'nki')
test_locked_load_swap = only(on_trainium(simulator.test_locked_load_swap), 'advance', 'nki')
test_stop_hold_release_reverse = only(on_trainium(simulator.test_stop_hold_release_reverse), 'advance', 'nki')
test_moving_guides_and_tail = only(on_trainium(simulator.test_moving_guides_and_tail), 'advance', 'nki')
test_nki_public_input_contract = on_trainium(simulator.test_nki_public_input_contract)
