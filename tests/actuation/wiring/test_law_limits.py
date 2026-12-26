"""Drive laws send their own force through the model's actuator limits, as ordinary actuation does.

The model has a hinge with a joint force range and gravity compensation through the actuators, an
actuator with a force range on it, and a slide with gravity compensation through the actuators. Each law's
committed force and joint load are the standard transmission (``forcerange=True``) of the force its
operator computes, with the moment rows of disabled channels at zero.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, errors, ops
from neuron_sim.actuation.drives.drive_fractional_delay.reference import History
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.01"/><worldbody>
<body gravcomp="1"><joint type="hinge" name="h" axis="0 1 0" actuatorgravcomp="true" actuatorfrcrange="-1 1"/>
<geom size=".1" pos=".3 0 0" mass="1"/></body>
<body pos="1 0 0" gravcomp="1"><joint type="slide" name="s" axis="0 0 1" actuatorgravcomp="true"/>
<geom size=".1" mass="1"/></body></worldbody>
<actuator>
<general joint="h" dyntype="filter" dynprm=".05" gainprm="100" ctrlrange="-1 1" actlimited="true" actrange="-1 1"
 forcelimited="true" forcerange="-.5 .5"/>
<general joint="h" dyntype="filter" dynprm=".05" gainprm="100" gear="2" ctrlrange="-1 1" actlimited="true"
 actrange="-1 1"/>
<general joint="s" dyntype="filter" dynprm=".1" gainprm="3" ctrlrange="-1 1" actlimited="true" actrange="-1 1"
 forcelimited="true" forcerange="-1 1"/>
</actuator></mujoco>'''
NENV = 2
HINGE, SLIDE = 0, 1
TIMESTEP = np.float32(.01)
RANGES = np.array([[-1, 1]] * 3, np.float32)
GAIN = np.array([100, 100, 3], np.float32)
BIAS = np.zeros(3, np.float32)
TAU_RISE, TAU_RELEASE = np.full(3, .05, np.float32), np.full(3, .2, np.float32)
OMEGA, DAMPING = np.array([30, 30, 20], np.float32), np.array([1, .5, 1], np.float32)
ENABLED = np.array([True, True, False])
ALL = np.ones(3, bool)


def write(sim):
    """Both environments start at rest position, moving toward a saturating command (env 1 negative)."""
    sim.write(qpos=np.zeros((NENV, 2), np.float32), qvel=np.array([[.1, -.2], [-.3, .4]], np.float32),
              act=np.array([[.5, .5, .3], [-.5, -.5, -.3]], np.float32),
              ctrl=np.array([[1, 1, 1], [-1, -1, -1]], np.float32))


def plain(xml=XML):
    """Model and data the step's actuation sees: the same state without the drive chain, after forward."""
    sim = Sim(xml, NENV)
    sim.attach(actuation.Options())
    write(sim)
    sim.forward()
    return sim._model, sim._data


def drive_lag(d):
    force = ops.reference('drive_lag')(d.act, d.ctrl, TIMESTEP, TAU_RISE, TAU_RELEASE, RANGES, RANGES, GAIN,
                                       BIAS).actuator_force
    return dict(tau_rise=TAU_RISE, tau_release=TAU_RELEASE, gain=GAIN, bias=BIAS), {}, force, ALL


def actuator_multirate_activation(d):
    period, phase = np.ones(3, np.int64), np.zeros(3, np.int64)
    force = ops.reference('actuator_multirate_activation')(
        np.broadcast_to(d.ctrl[:, None], (NENV, 2, 3)), period, phase, 2, TIMESTEP / 2, RANGES, RANGES, GAIN, BIAS,
        tau_rise=TAU_RISE, tau_release=TAU_RELEASE).actuator_force
    constants = dict(period=period, phase=phase, step_ticks=np.int64(2), gain=GAIN, bias=BIAS, tau_rise=TAU_RISE,
                     tau_release=TAU_RELEASE)
    return constants, {}, force, ALL


def actuator_second_order(d):
    force = ops.reference('actuator_second_order')(
        d.act, np.zeros_like(d.act), d.ctrl, TIMESTEP, OMEGA, DAMPING, RANGES, GAIN, BIAS, d.actuator_moment,
        enabled=ENABLED).actuator_force
    return dict(omega=OMEGA, damping=DAMPING, gain=GAIN, bias=BIAS, enabled=ENABLED), {}, force, ENABLED


def drive_fractional_delay(d):
    second = np.array([True, False, True])
    force = ops.reference('drive_fractional_delay')(
        History(np.zeros((NENV, 4), np.float32), np.zeros((NENV, 4, 3), np.float32), np.zeros(NENV, np.int32),
                np.zeros(NENV, np.int32)),
        np.zeros(NENV, np.float32), d.ctrl, np.float32(.005), TIMESTEP, d.act, np.zeros_like(d.act), RANGES, GAIN,
        BIAS, d.actuator_moment, linear=True, second_order=second, tau_rise=TAU_RISE, tau_release=TAU_RELEASE,
        ctrlrange=RANGES, omega=OMEGA, damping=DAMPING, enabled=ENABLED).actuator_force
    constants = dict(capacity=4, delay=np.float32(.005), second_order=second, gain=GAIN, bias=BIAS,
                     tau_rise=TAU_RISE, tau_release=TAU_RELEASE, omega=OMEGA, damping=DAMPING, enabled=ENABLED)
    return constants, {}, force, ENABLED


def drive_relay(d):
    constants = dict(engage=np.full(3, .2, np.float32), release=np.full(3, .1, np.float32),
                     min_dwell=np.zeros(3, np.float32), tau=np.full(3, .05, np.float32), gain=GAIN)
    force = ops.reference('drive_relay')(
        np.zeros((NENV, 3), np.int8), np.zeros((NENV, 3), np.float32), d.act, d.ctrl, d.actuator_length,
        d.actuator_moment, TIMESTEP, *constants.values(), enabled=ENABLED).actuator_force
    return {**constants, 'enabled': ENABLED}, {}, force, ENABLED


def drive_calibration_map(d):
    tables = dict(speed_axis=np.array([[-50, 50]], np.float32), command_axis=np.array([[-1, 1]], np.float32),
                  torque=np.array([[[-40, 40], [-40, 40]]], np.float32), loss=np.zeros((1, 2, 2), np.float32))
    force = ops.reference('drive_calibration_map')(d.actuator_moment, d.qvel, d.ctrl, np.int32(0), *tables.values(),
                                                   valid=ENABLED).actuator_force
    return dict(map_id=np.int32(0), valid=ENABLED, **tables), {}, force, ENABLED


LAWS = (drive_lag, actuator_multirate_activation, actuator_second_order, drive_fractional_delay, drive_relay,
        drive_calibration_map)


@pytest.mark.parametrize('law', LAWS, ids=lambda law: law.__name__)
def test_law_force_goes_through_the_model_limits(law):
    m, d = plain()
    constants, initial, operator_force, mask = law(d)
    sim = Sim(XML, NENV)
    sim.attach(actuation.Options(drive=ops.Use(law.__name__, **constants), initial=initial))
    write(sim)
    sim.step()
    after = sim.read('actuator_force', 'qfrc_actuator')

    moment = np.where(mask[None, :, None], d.actuator_moment, 0)
    force, load = ops.reference('actuation', 'transmit')(m, d, operator_force, moment, forcerange=True)
    force = np.where(mask, force, 0)
    assert_array_equal(after['actuator_force'], force)
    assert_array_equal(after['qfrc_actuator'], load)

    # the limits bite: the operator's force and its plain joint load are outside the model's ranges
    assert np.all(np.abs(operator_force[:, 0]) > .5)
    plain_load = np.einsum('euv,eu->ev', moment, operator_force) + d.qfrc_gravcomp
    assert np.all(np.abs(plain_load[:, HINGE]) > 1)
    assert_array_equal(np.abs(after['actuator_force'][:, 0]), .5)
    assert_array_equal(np.abs(after['qfrc_actuator'][:, HINGE]), 1)
    assert np.all(np.abs(after['actuator_force'][:, 2]) <= 1)
    # gravity compensation enters the slide's load, which has no joint force range
    assert np.all(d.qfrc_gravcomp[:, SLIDE] != 0)
    assert_array_equal(after['qfrc_actuator'][:, SLIDE], after['actuator_force'][:, 2] + d.qfrc_gravcomp[:, SLIDE])
    if not mask.all():
        assert_array_equal(after['actuator_force'][:, ~mask], 0)
        assert_array_equal(after['qfrc_actuator'][:, SLIDE], d.qfrc_gravcomp[:, SLIDE])


# the second actuator (gear 2 on the hinge) is in group 2, which the model turns off
GROUP_OFF = XML.replace('<option timestep="0.01"/>', '<option timestep="0.01" actuatorgroupdisable="2"/>').replace(
    'gainprm="100" gear="2"', 'gainprm="100" gear="2" group="2"')
# the first actuator has a delay, which the standard transmission does not support
DELAYED = XML.replace('forcelimited="true" forcerange="-.5 .5"', 'forcelimited="true" forcerange="-.5 .5" nsample="2" delay=".01"')


@pytest.mark.parametrize('law', LAWS, ids=lambda law: law.__name__)
def test_law_gives_no_force_through_a_disabled_actuator_group(law):
    assert GROUP_OFF != XML
    m, d = plain(GROUP_OFF)
    assert m.opt.disableactuator == 1 << 2
    constants, initial, operator_force, mask = law(d)
    sim = Sim(GROUP_OFF, NENV)
    sim.attach(actuation.Options(drive=ops.Use(law.__name__, **constants), initial=initial))
    write(sim)
    sim.step()
    after = sim.read('actuator_force', 'qfrc_actuator')

    assert np.all(operator_force[:, 1] != 0)
    assert_array_equal(after['actuator_force'][:, 1], 0)
    moment = np.where(mask[None, :, None], d.actuator_moment, 0)
    zeroed = operator_force.copy()
    zeroed[:, 1] = 0
    force, load = ops.reference('actuation', 'transmit')(m, d, zeroed, moment, forcerange=True)
    assert_array_equal(after['actuator_force'], np.where(mask, force, 0))
    assert_array_equal(after['qfrc_actuator'], load)


@pytest.mark.parametrize('law', LAWS, ids=lambda law: law.__name__)
def test_law_refuses_an_actuator_delay_when_attached(law):
    assert DELAYED != XML
    _, d = plain()
    constants, initial, _, _ = law(d)
    sim = Sim(DELAYED, NENV)
    with pytest.raises(errors.UnsupportedModelError, match=f'{law.__name__}.*actuator_delay'):
        sim.attach(actuation.Options(drive=ops.Use(law.__name__, **constants), initial=initial))


# drive laws that run the standard actuation operator on the whole model: they refuse what it cannot run
STANDARD = {
    'action_delay_batch': dict(capacity=np.int64(2), delay=0),
    'drive_irregular_clock': dict(capacity=np.int64(2), tau=TAU_RISE),
    'cam_profile_drive': dict(actuators=np.array([0]), angle=np.array([0, .25, .5], np.float32),
                              lift=np.array([0, .05, 0], np.float32), slope=np.array([.2, -.1, .2], np.float32)),
    'drive_slider_crank': dict(actuators=np.array([0]), crank=np.float32(.5), rod=np.float32(2),
                               offset=np.float32(.1), branch=np.float32(1), stroke=np.array([1.6, 2.3], np.float32)),
}


@pytest.mark.parametrize('name', sorted(STANDARD))
def test_standard_actuation_law_refuses_an_actuator_delay_when_attached(name):
    sim = Sim(DELAYED, NENV)
    with pytest.raises(errors.UnsupportedModelError, match=f'{name}.*actuator_delay'):
        sim.attach(actuation.Options(drive=ops.Use(name, **STANDARD[name])))


@pytest.mark.parametrize('name', sorted(STANDARD))
def test_standard_actuation_law_attaches_to_a_supported_model(name):
    Sim(XML, NENV).attach(actuation.Options(drive=ops.Use(name, **STANDARD[name])))
