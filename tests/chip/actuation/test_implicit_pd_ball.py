"""``pd_law="implicit_pd_ball"`` on a NeuronCore: the law's kernel runs inside the trainium step.

One step with the law on ``"trainium"`` is compared with the same step on ``"cpu"`` (the NumPy reference per
ball joint), and ``implicit_pd_ball`` by name on the device with its NumPy reference.
"""

import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.wiring import pd_law
from tests.actuation.pd.test_implicit_pd_ball import _batch, _check
from tests.actuation.wiring.test_implicit_pd_ball import STATE, ball_case, law_inputs, law_options, stepped

pytestmark = pytest.mark.chip


def test_implicit_pd_ball_step_on_trainium_matches_the_cpu_step():
    expected = stepped('cpu')
    actual = stepped('trainium')
    assert_array_equal(actual[STATE[2]], expected[STATE[2]])
    for name in (*STATE[:2], 'qfrc_actuator', 'qpos', 'qvel'):
        assert actual[name].shape == expected[name].shape, name
        assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-5, err_msg=name)


def test_implicit_pd_ball_step_on_trainium_launches_the_law_kernel():
    sim = ball_case(law_options(law_inputs()), 'trainium')
    sim.step()
    record = sim.last_run()
    assert record['device'] == 'trainium' and record['execution'] == 'chip'      # no segment fell back to the host
    segments = [step for step in record['steps'] if step.get('segment') == pd_law.SEGMENT]
    assert segments and all(step['device'] == 'trainium' for step in segments)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_implicit_pd_ball_by_name_on_trainium(count):
    inputs = _batch(count)
    _check(inputs, list(ops.run('implicit_pd_ball', **inputs, device='trainium')))
