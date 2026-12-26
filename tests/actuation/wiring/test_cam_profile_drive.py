import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import case, entry


def test_cam_profile_drive_replaces_transmission():
    profile = dict(angle=np.array([0, .25, .5], np.float32), lift=np.array([0, .05, 0], np.float32),
                   slope=np.array([.2, -.1, .2], np.float32))
    cams = np.array([0, 2])
    before = entry()
    start = case().read('qpos', 'qvel', 'qacc')
    sim = case(actuation.Options(drive=ops.Use('cam_profile_drive', actuators=cams, drive_efficiency=np.float32(.9),
                                               regen_efficiency=np.float32(.8), **profile)))
    sim.step()
    shaft = (start['qpos'][:, [0, 0]], start['qvel'][:, [0, 0]], start['qacc'][:, [0, 0]])
    force = before['actuator_force']
    # The reference is an inverse transmission (the shaft is the source): the actuator force enters negated,
    # with the two efficiencies swapped, and the shaft torque is the negated result.
    expected = ops.reference('cam_profile_drive')(*shaft, -force[:, cams], *profile.values(), np.float32(.8),
                                                  np.float32(.9))
    torque = -expected.drive_torque
    moment = before['actuator_moment'].copy()
    moment[:, cams] = 0
    qfrc = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    qfrc[:, 0] += torque.sum(axis=1)
    state = sim.solver('actuation').read()
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], force)
    np.testing.assert_allclose(after['qfrc_actuator'], qfrc, rtol=1e-6, atol=1e-6)
    for field, value in (('lift', expected.actuator_length), ('moment', expected.actuator_moment),
                         ('curvature', expected.curvature), ('torque', torque)):
        assert_array_equal(state[f'cam_profile_drive_{field}'], value)


def test_cam_profile_drive_never_creates_energy():
    """Power the actuator delivers reaches the shaft scaled by drive_efficiency; power the shaft sends back
    costs the shaft the actuator's share divided by regen_efficiency. The shaft never gets more than the
    actuator puts in."""
    profile = dict(angle=np.array([0, .25, .5], np.float32), lift=np.array([0, .05, 0], np.float32),
                   slope=np.array([.2, -.1, .2], np.float32))
    qvel = case().read('qvel')['qvel'][:, 0].astype(np.float64)
    sim = case(actuation.Options(drive=ops.Use('cam_profile_drive', actuators=np.array([0]),
                                               drive_efficiency=np.float32(.9), regen_efficiency=np.float32(.8),
                                               **profile)))
    sim.step()
    state = sim.solver('actuation').read()
    force = sim.read('actuator_force')['actuator_force'][:, 0].astype(np.float64)
    shaft = state['cam_profile_drive_torque'][:, 0].astype(np.float64) * qvel
    actuator = force * state['cam_profile_drive_moment'][:, 0].astype(np.float64) * qvel
    assert np.all(shaft <= actuator + 1e-6)
    delivering, returning = actuator > 0, actuator < 0
    np.testing.assert_allclose(shaft[delivering], .9 * actuator[delivering], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(shaft[returning], actuator[returning] / .8, rtol=1e-5, atol=1e-7)
