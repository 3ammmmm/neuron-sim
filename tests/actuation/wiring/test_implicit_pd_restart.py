import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation
from neuron_sim.actuation.pd import implicit_pd_restart as restart
from neuron_sim.actuation.wiring import implicit_pd_restart
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep=".125"/><worldbody><body>
    <joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
    <actuator><motor name="drive0" joint="slide" gear="2"/><motor name="drive1" joint="slide" gear="-1"/>
    </actuator></mujoco>"""


def _pd_sim(nenv=3, seed=5):
    sim = Sim(XML, nenv, 'reference')
    sim.attach(actuation.Options(implicit_pd=actuation.ImplicitPD(mass_response=np.ones((nenv, 1, 1), np.float32))))
    rng = np.random.default_rng(seed)
    sim.solver('actuation').write(
        pd_target_length=rng.uniform(-1, 1, (nenv, 2)).astype(np.float32),
        pd_target_velocity=rng.uniform(-1, 1, (nenv, 2)).astype(np.float32),
        pd_kp=rng.uniform(1, 4, (nenv, 2)).astype(np.float32),
        pd_kd=rng.uniform(.1, 1, (nenv, 2)).astype(np.float32),
        pd_selected=np.ones((nenv, 2), bool), pd_enabled=rng.integers(2, size=(nenv, 2)).astype(bool))
    sim.step()
    return sim


def test_implicit_pd_restart_save_and_restore():
    sim = _pd_sim()
    snapshot = sim.tool('implicit_pd_restart')
    direct = restart.save(sim._model, sim._data)
    assert snapshot.channels == direct.channels and snapshot.nenv == direct.nenv
    for name in restart.STATE:
        assert_array_equal(snapshot.state[name], direct.state[name], strict=True)
    sim.step(2)
    before = sim.solver('actuation').read(*restart.STATE)
    sim.tool('implicit_pd_restart', snapshot=snapshot, env_ids=[0, 2], src_ids=[2, 0])
    after = sim.solver('actuation').read(*restart.STATE)
    for name in restart.STATE:
        assert_array_equal(after[name][[0, 2]], snapshot.state[name][[2, 0]], strict=True)
        assert_array_equal(after[name][1], before[name][1], strict=True)


def test_implicit_pd_restart_needs_implicit_pd():
    sim = Sim(XML, 2, 'reference')
    sim.attach(actuation.Options())
    with pytest.raises(ValueError, match='implicit_pd'):
        sim.tool('implicit_pd_restart')


def test_implicit_pd_restart_refuses_device_batch():
    sim = Sim(XML, 1, 'reference')
    with pytest.raises(ValueError, match="'trainium'.*cpu or simulator"):
        implicit_pd_restart.run(sim, 'trn')
