"""implicit_pd_transfer on a NeuronCore: the simulator cases of tests/actuation/pd/test_implicit_pd_transfer.py with every kernel
launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.actuation.pd.test_implicit_pd_transfer'))
