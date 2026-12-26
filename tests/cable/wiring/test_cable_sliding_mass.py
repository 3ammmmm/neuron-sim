"""Sliding masses switched on as a cable term: before the step every slider advances on the frozen committed
chain of its cable, its load reaches the external force of the bound frame and its state is kept."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_heat import heated
from tests.cable.wiring.test_cable_twist import added

FORCE = (0.125, 0, -0.5)


def sliders(arc=(1.0, 2.5), count=COUNT, **fields):
    """Slider state of every environment: two sliders on cable 0 at ``arc`` with mass 0.5 and the given further
    fields (scalars or one row per slider, broadcast over the environments)."""
    state = {'cable_slider_arc': arc, 'cable_slider_mass': (0.5, 0.5), **fields}
    out = {}
    for name, value in state.items():
        value = np.asarray(value, np.float32)
        out[name] = np.broadcast_to(value, (count, *value.shape[-2:]) if value.ndim > 1 else (count, 2)).copy()
    return out


def rows(snapshot, material=False):
    """Environment and live slots (in increasing material order when asked) of every cable 0 with an edge."""
    for env in range(len(snapshot['node_id'])):
        slots = np.flatnonzero(snapshot['node_id'][env, 0] >= 0)
        if slots.size < 2:
            continue
        if material and snapshot['reverse'][env, 0]:
            slots = slots[::-1]
        yield env, slots


def expected(target, state, call, sliders=(), material=False):
    """Run ``call(env, slots)`` (a named tuple or a mapping) on the rows of ``target``; the named slider outputs
    over the slider grid of ``state`` (output -> state name; zero where ``state`` has no such field) and the nodal
    force (``node_force`` output) on the cable grid."""
    out = {name: np.array(state[name], copy=True) for name in dict(sliders).values() if name in state}
    force = np.zeros_like(target['position'])
    count = len(target['position'])
    for env, slots in rows(target, material):
        result = call(env, slots)
        result = result._asdict() if hasattr(result, '_asdict') else dict(result)
        for output, name in dict(sliders).items():
            value = np.asarray(result[output][0])
            out.setdefault(name, np.zeros((count, *value.shape), np.float32))[env] = value
        force[env, 0, slots] = result['node_force'][0]
    return out, force


def stepped(term, state, sliders, call, material=False):
    """Switch ``term`` on with ``state``, step once, compare the loads and the slider state with ``call``."""
    sim, target, _ = heated(term, state=state)
    bound = sim._data.controls.copy()
    want, force = expected(target, state, lambda env, slots: call(target, bound, env, slots), sliders, material)
    assert np.any(force != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + force)
    equal(controls[..., 0], bound[..., 0])
    got = added(sim, *want)
    for name, value in want.items():
        close(got[name], value)
    return sim


@pytest.mark.simulator
def test_sliding_mass_term():
    state = sliders(cable_slider_speed=(0.25, -0.125))
    reference = ops.reference('cable_sliding_mass')

    def call(target, bound, env, slots):
        return reference(target['position'][env, 0, slots][None], target['velocity'][env, 0, slots][None],
                         state['cable_slider_arc'][env][None], state['cable_slider_speed'][env][None],
                         state['cable_slider_mass'][env][None], FORCE, cases.DT, target['fixed'][env, 0, slots][None])

    stepped(ops.Use('cable_sliding_mass', external_force=FORCE), state,
            {'arc_length': 'cable_slider_arc', 'relative_speed': 'cable_slider_speed',
             'velocity': 'cable_slider_velocity'}, call)


@pytest.mark.simulator
def test_sliding_mass_listed_twice_is_refused():
    # two copies would both advance the sliders before every step and load the cable twice
    term = ops.Use('cable_sliding_mass', external_force=FORCE)
    with pytest.raises(ValueError, match='cable_sliding_mass is listed more than once'):
        heated(term, term, state=sliders(cable_slider_speed=(0.25, -0.125)))
