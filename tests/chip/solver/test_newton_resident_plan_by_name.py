"""``newton_resident_plan`` by name on a NeuronCore.

The resident plan of the whole Newton solve runs once on the device batch of a Sim, after one step whose solve
outputs are cleared, and gives the solve of the same step on device ``"reference"`` (the NumPy step). Every leaf of the plan runs on the chip
(the resident runtime launches every leaf on the device; the records count one launch per leaf and batch).
The scene is the two-slide problem of ``tests/solver/newton/test_newton_resident_plan.py``: limits and
friction loss active in some environments, islands disabled, three Newton rounds.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import Sim, ops

pytestmark = pytest.mark.chip

XML = """
<mujoco>
  <option gravity="0 0 -9.81" iterations="3" ls_iterations="4" tolerance="1e-8">
    <flag island="disable"/>
  </option>
  <worldbody><body>
    <joint type="slide" axis="1 0 0" range="-1 1" frictionloss="1"/>
    <joint type="slide" axis="0 1 0" range="-1 1"/>
    <geom size=".1" mass="1"/>
  </body></worldbody>
</mujoco>"""
FIELDS = ('qacc', 'qfrc_constraint', 'efc_force')


def _defer(data, name, value):
    """Replace field ``name`` of a device batch by a deferred constant: the batch holds no tensor for it until a
    launch writes one, and reading it before gives ``value``."""
    shape, dtype = data.fields[name]
    data.initial[name] = np.full(shape, value, dtype)
    data.tensors[name] = [None] * len(data.tensors[name])
    data.written.discard(name)


def _stepped(device, nenv):
    sim = Sim(XML, nenv, device)
    start = np.resize(np.array([(0., 0.), (0., 1.01), (1.01, 1.01)], np.float32), (nenv, 2))
    push = np.resize(np.array([(2., -3.), (0., 0.), (-1., 4.)], np.float32), (nenv, 2))
    sim.write(qpos=start, qvel=push)
    sim.step()
    return sim


@pytest.mark.parametrize('nenv', [7, 129])
def test_newton_resident_plan_by_name_on_trainium_matches_the_reference_solve(nenv):
    expected = _stepped('reference', nenv).read(*FIELDS)
    sim = _stepped('trainium', nenv)
    # The plan starts from the warm start the step's solve started from (zero, a fresh Sim), and the solve outputs
    # the step left are removed, so every value read below was written by the plan.
    _defer(sim._data, 'qacc_warmstart', 0)
    for name in FIELDS:
        _defer(sim._data, name, np.nan)
    assert np.isnan(sim.read('qacc')['qacc']).all()
    records = ops.run('newton_resident_plan', sim._model, sim._data, device='trainium')
    assert sim.last_run()['execution'] == 'chip'
    batches = -(-nenv // 128)
    assert len(records) == batches * len({record['path'] for record in records}) > 0, records
    assert all(record['seconds'] > 0 for record in records), records
    actual = sim.read(*FIELDS)
    for name in FIELDS:
        assert actual[name].shape == expected[name].shape, name
        assert np.isfinite(actual[name]).all(), name
        assert_allclose(actual[name], expected[name], rtol=1e-3, atol=1e-4, err_msg=name)
