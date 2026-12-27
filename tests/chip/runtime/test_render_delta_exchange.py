"""render_delta_exchange on a NeuronCore: the simulator cases of tests/runtime/sync/test_render_delta_exchange.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay_constraint import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.runtime.sync.test_render_delta_exchange'))
