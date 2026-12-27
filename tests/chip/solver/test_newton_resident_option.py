"""``ns.solver.Options(newton_resident=True)`` on a NeuronCore: newton_resident_plan replaces solve_newton inside
the trainium step.

Three steps with the option are compared with three steps of the same scene on ``"reference"`` (the NumPy step)
and on ``"trainium"`` without it (solve_newton); the step record shows the plan's segment and no solve_newton.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim.errors import OptionsError
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from tests.solver.newton.test_newton_resident_option import ISLANDS_OFF, XML

pytestmark = pytest.mark.chip

FIELDS = ('qpos', 'qvel', 'qacc', 'qfrc_constraint', 'efc_force')


def _sim(device, nenv, options=()):
    sim = Sim(ISLANDS_OFF, nenv, device, options=options)
    start = np.resize(np.array([(0., 0.), (0., .99), (.99, .99)], np.float32), (nenv, 2))
    push = np.resize(np.array([(2., -3.), (0., 4.), (5., 1.)], np.float32), (nenv, 2))
    sim.write(qpos=start, qvel=push)
    return sim


def _run(sim, steps=3):
    states = []
    for _ in range(steps):
        sim.step()
        states.append(sim.read(*FIELDS))
    return states


@pytest.mark.parametrize('nenv', [7, 129])
def test_the_resident_newton_step_matches_the_reference_and_the_default_trainium_step(nenv):
    expected = _run(_sim('reference', nenv))
    default = _run(_sim('trainium', nenv))
    actual = _run(_sim('trainium', nenv, (Options(newton_resident=True),)))
    for step, (want, plain, got) in enumerate(zip(expected, default, actual, strict=True)):
        for name in FIELDS:
            assert np.isfinite(got[name]).all(), (step, name)
            assert_allclose(got[name], want[name], rtol=1e-3, atol=1e-4, err_msg=f'step {step} {name} vs reference')
            assert_allclose(got[name], plain[name], rtol=1e-3, atol=1e-4, err_msg=f'step {step} {name} vs trainium')
    assert np.any(np.abs(actual[0]['efc_force']) > 0)            # the limits and friction loss are active


def test_the_step_launches_the_plan_in_place_of_solve_newton():
    sim = _sim('trainium', 7, (Options(newton_resident=True),))
    sim.step()
    record = sim.last_run()
    assert record['device'] == 'trainium' and record['execution'] == 'chip'
    segments = [step.get('segment') for step in record['steps']]
    assert 'newton_resident_plan' in segments and 'solve_newton' not in segments, segments


def test_islands_on_or_another_solver_is_refused_on_trainium():
    with pytest.raises(OptionsError, match='islands'):
        Sim(XML.format(flag=''), 1, 'trainium', options=(Options(newton_resident=True),))
    with pytest.raises(OptionsError, match='Newton'):
        Sim(ISLANDS_OFF.replace('<option ', '<option solver="CG" '), 1, 'trainium',
            options=(Options(newton_resident=True),))
