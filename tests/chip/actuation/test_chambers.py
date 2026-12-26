"""``Options(chambers=...)`` on a NeuronCore: the general drive kernel advances the chamber pressures in the step.

The chambers widen ``act`` after the resident batch is placed (``wiring/chambers.finish``); one step on
``"trainium"`` is compared with the same step on ``"cpu"``, and ``dual_chamber_drive`` by name on the device
with its NumPy reference.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim
from tests.actuation.drives.test_dual_chamber_drive import _check, _frame
from tests.actuation.wiring.test_chambers import IDS, NENV, XML, chambers, state

pytestmark = pytest.mark.chip

PRESSURE = np.array([[3, 2, 4, 1.5], [2, 2, 5, 3], [1.5, 4, 2, 2]], np.float32)
FIELDS = ('act', 'act_dot', 'actuator_force', 'qfrc_actuator', 'qpos', 'qvel')


def _stepped(device):
    sim = Sim(XML, NENV, device, dtype=np.float32)
    sim.attach(actuation.Options(drive='general', chambers=chambers()))
    act = np.concatenate([np.full((NENV, 1), .25, np.float32), PRESSURE], axis=1)
    sim.write(act=act, **state())
    sim.step()
    return sim, sim.read(*FIELDS)


def test_chambers_attach_on_trainium_widens_the_resident_batch():
    sim = Sim(XML, NENV, 'trainium', dtype=np.float32)
    sim.attach(actuation.Options(chambers=chambers()))
    for name in ('act', 'act_dot'):
        values = sim.read(name)[name]
        assert values.shape == (NENV, 5), name
        assert_array_equal(values[:, 1:], 0)
    sim.write(act=np.ones((NENV, 5), np.float32))
    sim.reset()
    assert_array_equal(sim.read('act')['act'], np.zeros((NENV, 5), np.float32))


def test_chambers_step_on_trainium_matches_the_cpu_step():
    _, expected = _stepped('cpu')
    sim, actual = _stepped('trainium')
    assert sim.last_run()['device'] == 'trainium'
    for name in FIELDS:
        assert actual[name].shape == expected[name].shape, name
        assert_allclose(actual[name], expected[name], rtol=1e-5, atol=1e-5, err_msg=name)
    assert np.any(actual['act'][:, 1:] != PRESSURE)                # the pressures moved
    assert_allclose(actual['actuator_force'][:, IDS], expected['actuator_force'][:, IDS], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dual_chamber_drive_by_name_on_trainium(nenv):
    inputs = _frame(nenv)
    actual = ops.run('dual_chamber_drive', **inputs, device='trainium')
    _check(actual, ops.run('dual_chamber_drive', **inputs), inputs)
