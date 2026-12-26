"""Implicit PD inputs written with ``sim.solver("actuation").write`` and ``Sim.reset``.

By default a reset row goes back to the inputs given at attach time. With ``persist=True`` the written
values become the reset values of the written rows, so per-environment gains survive later resets.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep=".125"/><worldbody><body>
    <joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
    <actuator><motor name="drive0" joint="slide" gear="2"/><motor name="drive1" joint="slide" gear="-1"/>
    </actuator></mujoco>"""


def _sim(nenv=3):
    initial = {'pd_kp': np.full((nenv, 2), 2.0, np.float32), 'pd_kd': np.full((nenv, 2), .5, np.float32)}
    sim = Sim(XML, nenv, 'reference')
    sim.attach(actuation.Options(implicit_pd=actuation.ImplicitPD(
        mass_response=np.ones((nenv, 1, 1), np.float32), initial=initial)))
    return sim, initial


def test_written_gains_last_until_reset_by_default():
    sim, initial = _sim()
    kp = np.arange(6, dtype=np.float32).reshape(3, 2) + 1
    sim.solver('actuation').write(pd_kp=kp)
    assert_array_equal(sim.solver('actuation').read('pd_kp')['pd_kp'], kp, strict=True)
    sim.step()
    sim.reset([1])
    after = sim.solver('actuation').read('pd_kp')['pd_kp']
    assert_array_equal(after[1], initial['pd_kp'][1], strict=True)
    assert_array_equal(after[[0, 2]], kp[[0, 2]], strict=True)


def test_persisted_gains_survive_reset():
    sim, initial = _sim()
    kp = np.array([[3, 4], [5, 6]], np.float32)
    kd = np.array([[.1, .2], [.3, .4]], np.float32)
    sim.solver('actuation').write(env_ids=[0, 2], persist=True, pd_kp=kp, pd_kd=kd)
    sim.step(2)
    sim.reset()
    after = sim.solver('actuation').read('pd_kp', 'pd_kd')
    assert_array_equal(after['pd_kp'][[0, 2]], kp, strict=True)
    assert_array_equal(after['pd_kd'][[0, 2]], kd, strict=True)
    assert_array_equal(after['pd_kp'][1], initial['pd_kp'][1], strict=True)
    assert_array_equal(after['pd_kd'][1], initial['pd_kd'][1], strict=True)


def test_persist_refuses_a_bad_shape_before_changing_anything():
    sim, initial = _sim()
    with pytest.raises(ValueError):
        sim.solver('actuation').write(persist=True, pd_kp=np.ones((2, 2), np.float32))
    sim.reset()
    assert_array_equal(sim.solver('actuation').read('pd_kp')['pd_kp'], initial['pd_kp'], strict=True)


def test_solver_reset_restores_implicit_pd_inputs():
    sim, initial = _sim()
    solver = sim.solver('actuation')
    persisted = np.array([[7, 8]], np.float32)
    solver.write(env_ids=[1], persist=True, pd_kp=persisted)
    solver.write(pd_kp=np.full((3, 2), 9, np.float32))
    sim.step()
    solver.reset([1])
    after = solver.read('pd_kp')['pd_kp']
    assert_array_equal(after[1], persisted[0], strict=True)
    assert_array_equal(after[[0, 2]], np.full((2, 2), 9, np.float32), strict=True)
    solver.reset()
    after = solver.read('pd_kp')['pd_kp']
    assert_array_equal(after[[0, 2]], initial['pd_kp'][[0, 2]], strict=True)
    assert_array_equal(after[1], persisted[0], strict=True)


def test_solver_reset_without_a_selected_drive_says_so():
    sim = Sim(XML, 2, 'reference')
    sim.attach(actuation.Options())
    with pytest.raises(ValueError, match='selected no drive'):
        sim.solver('actuation').reset()
