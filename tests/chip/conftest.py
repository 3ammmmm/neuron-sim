"""Chip tests that run a simulator test body through ``kernel_contract_checks.on_trainium`` must reach the device."""

import pytest


@pytest.fixture(autouse=True)
def _body_reached_trainium():
    from tests.support import kernel_contract_checks as _testing

    _testing.CHIP_BODY.update(armed=False, launches=0)
    yield
    armed, launches = _testing.CHIP_BODY["armed"], _testing.CHIP_BODY["launches"]
    _testing.CHIP_BODY.update(armed=False, launches=0)
    if armed:
        assert launches, "the test body never launched a kernel on the NeuronCore"
