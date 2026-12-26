"""Cable restart as a tool: export the committed step inputs, restore them later into the next frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, attached


@pytest.mark.simulator
def test_restart_tool():
    sim, _ = attached()
    solver = sim.solver('cable')
    restart = ops.locate('cable_restart', 'static')
    saved = sim.tool('cable_restart')
    exported = restart.export(sim._model, solver.committed())
    assert saved.keys() == exported.keys()
    for name, value in exported.items():
        equal(saved[name], value, err_msg=name)
    sim.step()
    solver.write()
    sim.step()
    committed = solver.committed()
    restored = sim.tool('cable_restart', saved=saved)
    expected = restart.restore(sim._model, saved, committed)
    assert restored.keys() == expected.keys()
    for name, value in expected.items():
        equal(restored[name], value, err_msg=name)
    equal(sim._data.masks[..., 1], 1)
    sim.step()
    fresh, _ = attached()
    fresh.step()
    cases.check(solver.committed(), fresh.solver('cable').committed(),
                ('position', 'velocity', 'length', 'tension', 'node_force', 'reaction'))


def _restarted(device):
    """Step twice, restore environment 0 from a save whose payout length differs, step once more."""
    import neuron_sim as ns
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    sim = Sim(XML, COUNT, device)
    target, controls = cases.inputs(COUNT, 0, None)
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls))
    solver = sim.solver('cable')
    saved = sim.tool('cable_restart')
    saved['length'] = saved['length'] + np.float32(0.25)
    sim.step()
    solver.write()
    sim.step()
    committed = solver.committed()
    assert np.any(committed['length'][0] != saved['length'][0])
    restored = sim.tool('cable_restart', saved=saved, env_ids=np.array([0]))
    equal(restored['length'][0], saved['length'][0])
    equal(restored['length'][1:], committed['length'][1:])
    sim.step()
    return solver.committed()


@pytest.mark.chip
def test_restart_tool_restores_length_on_trainium():
    """The resident handoff carries the restored payout length, as the simulator path does."""
    expected = _restarted('sim')
    actual = _restarted('trainium')
    cases.check(actual, expected, ('position', 'velocity', 'length', 'actual_change', 'tension', 'node_force',
                                   'reaction'))
