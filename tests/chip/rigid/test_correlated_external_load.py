"""Trainium: correlated random external loads with transported history, step by step against the NumPy reference with
the simulator test's bounds."""

import pytest

from tests.rigid.loads import test_correlated_external_load as simulated

pytestmark = pytest.mark.chip


@pytest.fixture
def run():
    from neuron_sim.rigid.loads.correlated_external_load import kernel as device
    from tests.support import kernel_contract_checks as _testing

    def on_chip(**case):
        model, data = device.bind(**case)
        kernel = device.build(model)
        with _testing.trainium_only() as scope:
            result = kernel.simulate(data)
        assert scope.launches == (data.nenv + 127) // 128
        return result.load, device.LoadHistory(result.common, result.independent)

    return on_chip


def test_unselected_history_on_trainium(run):
    simulated.test_unselected_history(run)


@pytest.mark.parametrize('target', [None, 0, -3, 4])
def test_kernel_silent_slots_on_trainium(run, target):
    simulated.test_kernel_silent_slots(run, target)


def test_switching_variable_steps_on_trainium(run):
    simulated.test_switching_variable_steps(run)


@pytest.mark.parametrize('paused', [False, True])
def test_partial_reset_invalid_on_trainium(run, paused):
    simulated.test_partial_reset_invalid(run, paused)


def test_mixed_tail_on_trainium(run):
    simulated.test_mixed_tail(run)


def test_overlapping_eccentric_slots_on_trainium(run):
    simulated.test_overlapping_eccentric_slots(run)


def test_three_groups_and_wide_targets_on_trainium(run):
    simulated.test_three_groups_and_wide_targets(run)


def test_tiny_and_long_intervals_on_trainium(run):
    simulated.test_tiny_and_long_intervals(run)
