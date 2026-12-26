import numpy as np

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_actuator_antagonistic import loads
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_torsion_chain_transmits_last_segment_torque_in_step():
    inertia = np.array([.02, .01, .5], np.float32)
    stiffness = np.array([[80, 60], [50, 40], [90, 70]], np.float32)
    damping = np.array([.4, .3], np.float32)
    constants = dict(inertia=inertia, stiffness=stiffness, damping=damping)
    rng = np.random.default_rng(31)
    velocity = rng.uniform(-1, 1, (NENV, 3, 3)).astype(np.float32)
    twist = rng.uniform(-.05, .05, (NENV, 3, 2)).astype(np.float32)
    before, extra = entry(), loads()
    sim = case(actuation.Options(inserts=(ops.Use('drive_torsion_chain', **constants),),
                                 initial={'drive_torsion_chain_velocity': velocity,
                                          'drive_torsion_chain_twist': twist}))
    sim.step()
    nodes = velocity.copy()
    nodes[:, :, -1] = extra['actuator_velocity']
    expected = [ops.reference('drive_torsion_chain')(
        nodes[:, slot], twist[:, slot], before['actuator_length'][:, slot],
        np.stack((before['actuator_force'][:, slot], np.zeros(NENV, np.float32)), axis=1), TIMESTEP, inertia,
        stiffness[slot], damping) for slot in range(3)]
    state = sim.solver('actuation').read()
    for field, name in (('velocity', 'qvel'), ('twist', 'twist'), ('segment_torque', 'segment_torque'),
                        ('dissipation', 'dissipation'), ('load_angle', 'load_angle'),
                        ('load_velocity', 'load_velocity')):
        np.testing.assert_allclose(state[f'drive_torsion_chain_{field}'],
                                   np.stack([getattr(item, name) for item in expected], axis=1), rtol=1e-5, atol=1e-6)
    force = np.stack([item.load_torque for item in expected], axis=1)
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], force, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(after['qfrc_actuator'], projected(before, after['actuator_force']), rtol=1e-6,
                               atol=1e-6)
