"""Trainium: mocap pose sequences selected per step, bitwise against incremental MjData writes as in the simulator
test."""

import pytest

from tests.rigid.core import test_resident_mocap_sequence as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('hold', [False, True])
@pytest.mark.parametrize('count,evaluations', [(1, 1), (2, 4)])
def test_block_on_trainium(nenv, hold, count, evaluations):
    from tests.support import kernel_contract_checks as _testing

    with _testing.trainium_only() as scope:
        simulated.test_block(nenv, hold, count, evaluations)
    assert scope.launches == (nenv + 127) // 128


def test_address_order_and_padding_on_trainium():
    from tests.support import kernel_contract_checks as _testing

    with _testing.trainium_only() as scope:
        simulated.test_address_order_and_padding()
    assert scope.launches == 1
