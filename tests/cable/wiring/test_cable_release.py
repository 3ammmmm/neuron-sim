"""End bindings switched on as a cable term: before the step every bound end of the cable advances its overload
history, and the loads of the bindings that hold reach the external force of the bound frame."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import close
from tests.cable.wiring.test_cable_end_buffer import loaded
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_sliding_mass import rows
from tests.cable.wiring.test_cable_twist import added

RELEASE = dict(binding_force=(0, 0, -0.25), threshold=(0.001, 0.5), duration=0.5)


@pytest.mark.simulator
def test_release_term():
    sim, target, _ = heated(ops.Use('cable_release', **RELEASE), state={})
    bound = sim._data.controls.copy()
    state = added(sim, 'cable_connected', 'cable_overload_time')
    reference = ops.reference('cable_release')
    want = {name: np.array(value, copy=True) for name, value in state.items()}
    force = np.zeros_like(target['position'])
    for env, slots in rows(target):
        count = len(slots) - 1
        index = np.array([count, 0]) if target['reverse'][env, 0] else np.array([0, count])
        edge, side = np.minimum(index, count - 1), (index != 0).astype(int)
        connected = np.zeros((1, count, 2), bool)
        timer, threshold, duration = (np.zeros((1, count, 2), np.float32) for _ in range(3))
        load = np.zeros((1, count, 2, 3), np.float32)
        connected[0, edge, side] = state['cable_connected'][env, 0] != 0
        timer[0, edge, side] = state['cable_overload_time'][env, 0]
        threshold[0, edge, side] = RELEASE['threshold']
        duration[0, edge, side] = RELEASE['duration']
        load[0, edge, side] = RELEASE['binding_force']
        edges = np.stack((np.arange(count), np.arange(1, count + 1)), axis=1)
        result = reference(target['position'][env, 0, slots][None], target['velocity'][env, 0, slots][None],
                           bound[env, 0, slots, 0][None], edges, target['reference_length'][env, 0, slots[:-1]][None],
                           bound[env, 0, slots[:-1], 8][None], bound[env, 0, slots[:-1], 9][None],
                           bound[env, 0, slots, 1:4][None], cases.DT, load, connected, timer, threshold, duration,
                           fixed=target['fixed'][env, 0, slots][None])
        want['cable_connected'][env, 0] = result.connected[0, edge, side]
        want['cable_overload_time'][env, 0] = result.overload_time[0, edge, side]
        force[env, 0, slots[index]] += result.binding_force[0, edge, side]
    assert np.any(force != 0)
    assert np.any(want['cable_connected'] == 0)
    loaded(sim, bound, force)
    got = added(sim, *want)
    for name, value in want.items():
        close(got[name], value)
