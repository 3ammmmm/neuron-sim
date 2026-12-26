import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation
from tests.actuation.wiring.test_drive_lag import case

FIELDS = ('qpos', 'qvel', 'act', 'act_dot', 'actuator_force', 'qfrc_actuator')


def _stepped(device, drive=None):
    sim = case(actuation.Options(drive=drive), device)
    sim.step()
    return sim.read(*FIELDS)


def test_resident_act_derivative_pack_step_matches_actuation():
    plain = _stepped('reference')
    packed = _stepped('reference', 'resident_act_derivative_pack')
    for name in FIELDS:
        assert_array_equal(packed[name], plain[name])


@pytest.mark.simulator
def test_resident_act_derivative_pack_kernel_in_step():
    plain = _stepped('sim')
    packed = _stepped('sim', 'resident_act_derivative_pack')
    for name in FIELDS:
        assert_array_equal(packed[name], plain[name])
