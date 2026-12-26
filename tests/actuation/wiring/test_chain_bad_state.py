"""One environment with a non-finite state does not stop the drive chain: the others step as without it."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim
from tests.actuation.wiring import test_drive_slider_crank as crank
from tests.actuation.wiring.test_drive_lag import NENV, case

GOOD = [0, 2]
DIVERGED = 1


def crank_case(options):
    """The slider-crank model of ``test_drive_slider_crank`` in its fixed state."""
    sim = Sim(crank.XML, crank.NENV)
    sim.attach(options)
    rng = np.random.default_rng(53)
    sim.write(qpos=rng.uniform(-3, 3, (crank.NENV, 2)).astype(np.float32),
              qvel=rng.uniform(-2, 2, (crank.NENV, 2)).astype(np.float32),
              ctrl=rng.uniform(-6, 6, (crank.NENV, 2)).astype(np.float32))
    return sim


def stepped(build, options, diverged, writes=None):
    """One step of ``build(options)``; with ``diverged`` environment 1's velocity is NaN first."""
    sim = build(options)
    if writes:
        sim.solver('actuation').write(**writes)
    if diverged:
        qvel = sim.read('qvel')['qvel'].copy()
        qvel[DIVERGED] = np.nan
        sim.write(qvel=qvel)
    before = sim.solver('actuation').read()
    sim.step()
    return sim, before


def other_rows_unchanged(build, options, state, writes=None):
    """The diverged row keeps its NaN and its member state; the other rows match a run without the NaN."""
    bad, before = stepped(build, options, True, writes)
    clean, _ = stepped(build, options, False, writes)
    got, expected = bad.read(*state), clean.read(*state)
    for name in state:
        assert_array_equal(got[name][GOOD], expected[name][GOOD], err_msg=name)
    assert np.isnan(got['qvel'][DIVERGED]).all()
    got, expected = bad.solver('actuation').read(), clean.solver('actuation').read()
    for name in expected:
        assert_array_equal(got[name][GOOD], expected[name][GOOD], err_msg=name)
        assert_array_equal(got[name][DIVERGED], before[name][DIVERGED], err_msg=name)


def test_nan_state_under_drive_backlash_keeps_the_other_rows():
    constants = dict(gap=np.array([.01, .02, 0], np.float32), stiffness=np.array([300, 200, 100], np.float32),
                     damping=np.array([2, 1, .5], np.float32),
                     forcerange=np.array([[-5, 5], [-4, 4], [-3, 3]], np.float32))
    rng = np.random.default_rng(7)
    writes = dict(drive_backlash_input_pos=rng.uniform(-.2, .2, (NENV, 3)).astype(np.float32),
                  drive_backlash_input_vel=rng.uniform(-1, 1, (NENV, 3)).astype(np.float32))
    options = actuation.Options(inserts=(ops.Use('drive_backlash', **constants),))
    other_rows_unchanged(case, options, ('act', 'actuator_force', 'qfrc_actuator', 'qpos', 'qvel'), writes)


def test_nan_state_under_drive_slider_crank_keeps_the_other_rows():
    options = actuation.Options(drive=ops.Use('drive_slider_crank', actuators=np.array([0]), **crank.GEOMETRY))
    other_rows_unchanged(crank_case, options, ('actuator_force', 'qfrc_actuator', 'qpos', 'qvel'))
