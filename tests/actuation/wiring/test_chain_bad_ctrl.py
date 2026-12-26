"""The drive chain applies the bad-control guard of ordinary actuation: one bad environment gets zero control."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring.chain import guarded_ctrl
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, XML, case

STATE = ('act', 'actuator_force', 'qfrc_actuator', 'qpos', 'qvel')


def stepped(options, value):
    """``case`` with the chain of ``options`` after one step, with environment 1's first control set to ``value``."""
    sim = case(options)
    ctrl = sim.read('ctrl')['ctrl'].copy()
    ctrl[1, 0] = value
    sim.write(ctrl=ctrl)
    sim.step()
    return sim


def same_as_zero_control(options, value):
    """The bad row steps as if its controls were all zero; the other rows step as usual."""
    bad = stepped(options, value)
    zero = case(options)
    ctrl = zero.read('ctrl')['ctrl'].copy()
    ctrl[1] = 0
    zero.write(ctrl=ctrl)
    zero.step()
    got, expected = bad.read(*STATE), zero.read(*STATE)
    for name in STATE:
        assert np.isfinite(got[name]).all(), name
        assert_array_equal(got[name], expected[name])
    got, expected = bad.solver('actuation').read(), zero.solver('actuation').read()
    for name in expected:
        assert_array_equal(got[name], expected[name])
    assert not np.isfinite(bad.read('ctrl')['ctrl'][1, 0])


def test_nan_ctrl_under_drive_slew_zeroes_only_its_row():
    constants = dict(rise=np.float32(2), fall=np.float32(5), lower=np.float32(-1), upper=np.float32(1))
    same_as_zero_control(actuation.Options(inserts=(ops.Use('drive_slew', **constants),)), np.nan)


def test_nan_ctrl_under_drive_lag_keeps_the_activation_finite():
    gain, bias = np.array([4, 2, 3], np.float32), np.array([0, 0, .5], np.float32)
    options = actuation.Options(drive=ops.Use('drive_lag', tau_rise=np.float32(.05), tau_release=np.float32(.2),
                                              gain=gain, bias=bias))
    same_as_zero_control(options, np.nan)


def test_guarded_ctrl_matches_ordinary_actuation():
    model = Sim(XML, NENV, 'reference')._model
    ctrl = np.array([[.5, 1, -.5], [np.nan, 0, 0], [1e11, 0, 0], [np.inf, -np.inf, 0]], np.float32)
    guarded = guarded_ctrl(model, ctrl)
    assert_array_equal(guarded[0], ctrl[0])
    assert_array_equal(guarded[1], 0)
    # Every actuator of the model is ctrl-limited, so 1e11 is clamped before the check, as actuation does,
    # and the row is kept as given; an infinite value becomes the bound actuation would apply.
    assert_array_equal(guarded[2], ctrl[2])
    assert_array_equal(guarded[3], [1, -2, 0])
    assert np.isnan(ctrl[1, 0])
