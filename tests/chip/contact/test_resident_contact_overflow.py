"""Trainium: per-environment contact overflow counts and flags over the frame sequences of the simulator test, checked
against the NumPy reference as there."""

import pytest

from tests.contact.core import test_resident_contact_overflow as simulated

pytestmark = pytest.mark.chip


@pytest.fixture
def launch():
    def run(leaf, number, args):
        from tests.support import kernel_contract_checks as _testing

        with _testing.trainium_only() as scope:
            result = leaf.simulate_batch(*args)
        assert scope.launches == 1
        return result

    return run


@pytest.mark.parametrize('case', simulated.CASES)
def test_counts_on_trainium(launch, case):
    simulated.test_counts(launch, case)


@pytest.mark.parametrize('cap', [None, 0, 1, 5])
def test_model_capacity_on_trainium(launch, cap):
    simulated.test_model_capacity(launch, cap)


def test_no_pairs_on_trainium(launch):
    simulated.test_no_pairs(launch)


@pytest.mark.parametrize('cap', [None, 37])
def test_heightfield_pair_filter_on_trainium(launch, cap):
    simulated.test_heightfield_pair_filter(launch, cap)


def test_cross_block_on_trainium(launch):
    simulated.test_cross_block(launch)


def test_two_frames_tail_on_trainium(launch):
    simulated.test_two_frames_tail(launch)
