import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_smooth_allocation_reallocates_joint_loads_in_step():
    constants = dict(lower=np.float32(-3), upper=np.float32(3), rise=np.float32(80), fall=np.float32(80),
                     weight=np.float32(.1), change_weight=np.float32(.5), available=np.array([True, True, False]))
    previous = np.random.default_rng(107).uniform(-1, 1, (NENV, 3)).astype(np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_smooth_allocation', **constants),),
                                 initial={'drive_smooth_allocation_previous': previous}))
    sim.step()
    c = constants
    expected = ops.reference('drive_smooth_allocation')(
        before['qfrc_actuator'], before['actuator_moment'], previous, TIMESTEP, c['lower'], c['upper'], c['rise'],
        c['fall'], available=c['available'], weight=c['weight'], change_weight=c['change_weight'])
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_smooth_allocation_previous'], expected.history)
    assert_array_equal(state['drive_smooth_allocation_unmet'], expected.unmet)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))


GRAVCOMP = '''<mujoco><option timestep="0.01"/><worldbody>
<body gravcomp="1"><joint type="slide" name="s" axis="0 0 1" actuatorgravcomp="true"/><geom size=".1" mass="2"/>
</body></worldbody><actuator><motor joint="s"/></actuator></mujoco>'''


def test_drive_smooth_allocation_counts_gravity_compensation_once():
    """The target leaves out the actuator gravity compensation, which the transmission adds back once."""
    ctrl = np.array([[1.5], [-2]], np.float32)
    plain = Sim(GRAVCOMP, len(ctrl))
    plain.attach(actuation.Options())
    plain.write(ctrl=ctrl.copy())
    plain.forward()
    gravcomp = plain.read('qfrc_gravcomp')['qfrc_gravcomp']
    assert np.all(gravcomp != 0)
    constants = dict(lower=np.float32(-100), upper=np.float32(100), rise=np.float32(1e6), fall=np.float32(1e6),
                     weight=np.float32(1e-6), change_weight=np.float32(0))
    sim = Sim(GRAVCOMP, len(ctrl))
    sim.attach(actuation.Options(inserts=(ops.Use('drive_smooth_allocation', **constants),)))
    sim.write(ctrl=ctrl.copy())
    sim.step()
    after = sim.read('actuator_force', 'qfrc_actuator')
    np.testing.assert_allclose(after['actuator_force'], ctrl, rtol=1e-4)
    np.testing.assert_allclose(after['qfrc_actuator'], after['actuator_force'] + gravcomp, rtol=1e-5, atol=1e-5)
    unmet = sim.solver('actuation').read()['drive_smooth_allocation_unmet']
    np.testing.assert_allclose(unmet, 0, atol=1e-3)
