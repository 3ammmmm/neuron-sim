"""joint_reset_sample on a NeuronCore: the simulator cases of tests/io/reset/test_joint_reset_sample.py with every
kernel launch on the chip, against the same reference and the same tolerances."""

import pytest

from tests.io.reset import test_joint_reset_sample as cases
from tests.io.reset.test_joint_reset_sample import run  # noqa: F401  (the module's kernel fixture)
from tests.support.chip_replay_constraint import on_device

pytestmark = pytest.mark.chip


class TestChip(cases.TestSimulation):
    @pytest.fixture(autouse=True)
    def on_chip(self):
        with on_device() as counter:
            yield
        if not counter.launches:
            pytest.skip('this case launches no kernel')
