"""drive_wakeup as a before term with the solver topic's sleep advance: a changed command wakes its island."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options as SolverOptions
from neuron_sim.solver.solver import Sleep
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS
from tests.solver.wiring.test_sleep_constraint_target import asleep

XML = '''<mujoco><option timestep="0.125" gravity="0 0 0"/>
<worldbody><body><joint name="x" type="slide"/><geom size="0.1" mass="1"/></body></worldbody>
<actuator><motor joint="x"/><motor joint="x"/></actuator></mujoco>'''
TRANSMISSION = np.array([[True, False, False], [False, False, True]])


def build(**constants):
    sleep = Sleep(nbody=3, nedge=1, initial=asleep(), **PARAMS)
    term = ops.Use('drive_wakeup', transmission=TRANSMISSION, **constants)
    return Sim(XML, 1, 'reference', options=(SolverOptions(sleep=sleep), actuation.Options(terms=(term,))))


def test_drive_wakeup_wakes_the_island_of_a_changed_drive():
    sim = build()
    solver, drives = sim.solver('solver'), sim.solver('actuation')
    sim.write(ctrl=np.zeros((1, 2), np.float32))
    sim.step()
    assert solver.read('sleeping')['sleeping'].all()
    assert_array_equal(drives.read('drive_wakeup_primed')['drive_wakeup_primed'], [[True]])

    ctrl = np.array([[1, 0]], np.float32)
    sim.write(ctrl=ctrl)
    state = solver.read('body_island', 'quiet_time', 'sleeping', 'edges', 'valid')
    reference = drives.read('drive_wakeup_reference')['drive_wakeup_reference']
    expected = ops.reference('drive_wakeup')(
        ctrl, reference, np.ones((1, 2), bool), TRANSMISSION, state['body_island'], state['quiet_time'],
        state['sleeping'], state['edges'], state['valid'], reset=False)
    assert_array_equal(expected.changed, [[True, False]])
    assert_array_equal(expected.wake, [[True, True, False]])
    sim.step()
    assert_array_equal(solver.read('sleeping')['sleeping'], [[False, False, True]])
    assert_array_equal(drives.read('drive_wakeup_reference')['drive_wakeup_reference'], expected.reference)


def test_drive_wakeup_needs_the_sleep_advance():
    term = ops.Use('drive_wakeup', transmission=TRANSMISSION)
    sim = Sim(XML, 1, 'reference', options=(actuation.Options(terms=(term,)),))
    with pytest.raises(ValueError, match='solver.Options\\(sleep=...\\)'):
        sim.step()


def test_drive_wakeup_without_transmission_is_refused_at_attach():
    sleep = Sleep(nbody=3, nedge=1, initial=asleep(), **PARAMS)
    with pytest.raises(ValueError, match=r"missing \['transmission'\]"):
        Sim(XML, 1, 'reference', options=(SolverOptions(sleep=sleep), actuation.Options(terms=('drive_wakeup',))))


def test_drive_wakeup_compares_a_nonfinite_command_as_zero_control():
    sim = build()
    solver, drives = sim.solver('solver'), sim.solver('actuation')
    sim.write(ctrl=np.zeros((1, 2), np.float32))
    sim.step()
    sim.write(ctrl=np.array([[np.nan, 0]], np.float32))
    sim.step()
    assert solver.read('sleeping')['sleeping'].all()
    assert_array_equal(drives.read('drive_wakeup_reference')['drive_wakeup_reference'], [[0, 0]])
