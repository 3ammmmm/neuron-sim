import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim
from tests.actuation.wiring import test_drive_slider_crank as crank_case
from tests.actuation.wiring.test_drive_lag import TIMESTEP, case, entry

LIMITED = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="slide" name="a" axis="1 0 0" actuatorfrcrange="-3 3"/><geom size=".1" mass="1"/></body>
</worldbody><actuator><motor joint="a"/></actuator></mujoco>'''
CTRL = np.array([[10], [-10], [2]], np.float32)


def thermal(nenv, nu, lower, upper):
    """A drive_thermal insert at ambient temperature: it only clips the law force to [lower, upper]."""
    constants = dict(lower=np.float32(lower), upper=np.float32(upper), ambient=np.float32(25),
                     capacity=np.float32(10), conductance=np.float32(.5), loss_coeff=np.float32(.1),
                     onset=np.float32(60), cutoff=np.float32(120))
    temperature = np.full((nenv, nu), 25, np.float32)
    return constants, temperature


def limited_case(options=None):
    sim = Sim(LIMITED, len(CTRL))
    sim.attach(actuation.Options() if options is None else options)
    sim.write(ctrl=CTRL.copy())
    return sim


def test_force_insert_keeps_joint_force_limits():
    constants, temperature = thermal(len(CTRL), 1, -5, 5)
    plain = limited_case()
    plain.forward()
    before = plain.read('actuator_force', 'actuator_moment', 'qfrc_actuator')
    assert_array_equal(before['qfrc_actuator'], [[3], [-3], [2]])
    sim = limited_case(actuation.Options(inserts=(ops.Use('drive_thermal', **constants),),
                                         initial={'drive_thermal_temperature': temperature}))
    sim.step()
    expected = ops.reference('drive_thermal')(temperature, before['actuator_force'], TIMESTEP, **constants)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['actuator_force'], [[5], [-5], [2]])
    load = np.einsum('euv,eu->ev', before['actuator_moment'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], np.clip(load, -3, 3))
    assert_array_equal(after['qfrc_actuator'], [[3], [-3], [2]])


def test_force_insert_goes_through_the_cam():
    profile = dict(angle=np.array([0, .25, .5], np.float32), lift=np.array([0, .05, 0], np.float32),
                   slope=np.array([.2, -.1, .2], np.float32))
    cams = np.array([0, 2])
    constants, temperature = thermal(3, 3, -.5, .5)
    before = entry()
    start = case().read('qpos', 'qvel', 'qacc')
    sim = case(actuation.Options(drive=ops.Use('cam_profile_drive', actuators=cams, drive_efficiency=np.float32(.9),
                                               regen_efficiency=np.float32(.8), **profile),
                                 inserts=(ops.Use('drive_thermal', **constants),),
                                 initial={'drive_thermal_temperature': temperature}))
    sim.step()
    force = ops.reference('drive_thermal')(temperature, before['actuator_force'], TIMESTEP,
                                           **constants).actuator_force
    shaft = (start['qpos'][:, [0, 0]], start['qvel'][:, [0, 0]], start['qacc'][:, [0, 0]])
    # Inverse transmission: the actuator force enters negated with the efficiencies swapped.
    loaded = ops.reference('cam_profile_drive')(*shaft, -force[:, cams], *profile.values(), np.float32(.8),
                                                np.float32(.9))
    moment = before['actuator_moment'].copy()
    moment[:, cams] = 0
    qfrc = np.einsum('euv,eu->ev', moment, force)
    qfrc[:, 0] -= loaded.drive_torque.sum(axis=1)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    np.testing.assert_allclose(after['qfrc_actuator'], qfrc, rtol=1e-6, atol=1e-6)


def test_force_insert_goes_through_the_slider_crank():
    geometry = crank_case.GEOMETRY
    constants, temperature = thermal(crank_case.NENV, 2, -1, 1)
    plain = crank_case._case()
    plain.forward()
    before = plain.read('actuator_force', 'actuator_moment')
    sim = crank_case._case(actuation.Options(drive=ops.Use('drive_slider_crank', actuators=np.array([0]), **geometry),
                                             inserts=(ops.Use('drive_thermal', **constants),),
                                             initial={'drive_thermal_temperature': temperature}))
    start = sim.read('qpos', 'qvel')
    sim.step()
    law = ops.reference('drive_slider_crank')(start['qpos'][:, [0]], start['qvel'][:, [0]],
                                              before['actuator_force'][:, [0]], *geometry.values(), np.float32(.01))
    law_force = before['actuator_force'].copy()
    law_force[:, 0] = law.actuator_force[:, 0]
    inserted = ops.reference('drive_thermal')(temperature, law_force, TIMESTEP, **constants).actuator_force
    loaded = ops.reference('drive_slider_crank')(start['qpos'][:, [0]], start['qvel'][:, [0]], inserted[:, [0]],
                                                 *geometry.values(), np.float32(.01))
    force = inserted.copy()
    force[:, 0] = loaded.actuator_force[:, 0]
    moment = before['actuator_moment'].copy()
    moment[:, 0] = 0
    qfrc = np.einsum('euv,eu->ev', moment, force)
    qfrc[:, 0] += loaded.qfrc_actuator[:, 0]
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    np.testing.assert_allclose(after['qfrc_actuator'], qfrc, rtol=1e-6, atol=1e-6)


def test_stored_refuses_an_integer_state_that_outgrows_its_field():
    """A member's integer state is checked against the range of its field before the cast: a clock past the
    int32 range is refused with a ValueError naming the field and the environment, not wrapped."""
    from neuron_sim.actuation.wiring import chain

    target = np.zeros((2, 1), np.int32)
    kept = chain.stored('law_clock', np.array([[5], [2**31 - 1]], np.int64), target)
    assert kept.dtype == np.int32
    assert_array_equal(kept, [[5], [2**31 - 1]])
    with pytest.raises(ValueError, match='law_clock reaches 2147483648 in environment 1'):
        chain.stored('law_clock', np.array([[5], [2**31]], np.int64), target)
    with pytest.raises(ValueError, match='law_count reaches -1 in environment 0'):
        chain.stored('law_count', np.array([-1, 3], np.int64), np.zeros(2, np.uint64))
    wide = chain.stored('law_clock', np.array([2**40, 3], np.int64), np.zeros(2, np.uint64))
    assert wide.dtype == np.uint64 and int(wide[0]) == 2**40
    assert chain.stored('law_value', np.array([1.5, 2.5]), np.zeros(2, np.float32)).dtype == np.float32
