"""contact_pair_events as a query: start, stay and end events of the contacting geometry pairs of a simulation."""

import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.contact.wiring import _state
from neuron_sim.sim import Sim

STEPS = 25
FLOOR_BOX = (0, 1)


def resting(nenv=2, device='reference'):
    """A boxstack simulation stepped until the bottom box and the stack above it touch."""
    sim = Sim(str(neuron_sim.asset('boxstack/boxstack.xml')), nenv, device)
    sim.step(STEPS)
    return sim


def expected_frame(sim, generation, previous=None):
    """The reference on the active slots of the current state, enumerated slot by slot."""
    fields = sim.read('contact_cand', 'contact_geom')
    force = _state.local_force(sim)
    dt = sim._model.opt.timestep
    nenv, slots = fields['contact_cand'].shape
    geom = np.zeros((nenv, slots, 2), fields['contact_geom'].dtype)
    impulse = np.zeros((nenv, slots), force.dtype)
    count = np.zeros(nenv, np.int64)
    for env in range(nenv):
        for slot in range(slots):
            if fields['contact_cand'][env, slot] >= 0:
                geom[env, count[env]] = fields['contact_geom'][env, slot]
                impulse[env, count[env]] = force[env, slot, 0] * force.dtype.type(dt)
                count[env] += 1
    return ops.reference('contact_pair_events')(geom, count, impulse, generation, dt, previous)


def test_contact_pair_events_follow_the_contacts():
    sim = resting()
    generation = np.zeros(2, np.int64)
    first = sim.query('contact_pair_events')
    assert first == expected_frame(sim, generation)
    assert all(event.phase == 'start' for row in first.events for event in row)
    assert all(FLOOR_BOX in {event.geom for event in row} for row in first.events)

    sim.step()
    second = sim.query('contact_pair_events', previous=first)
    assert second == expected_frame(sim, generation, first)
    for row in second.events:
        stay = {event.geom: event for event in row if event.phase == 'stay'}
        assert FLOOR_BOX in stay and stay[FLOOR_BOX].duration > sim._model.opt.timestep / 2

    renewed = np.ones(2, np.int64)
    third = sim.query('contact_pair_events', generation=renewed, previous=second)
    assert third == expected_frame(sim, renewed, second)
    for row in third.events:
        assert {event.phase for event in row} == {'start', 'end'}


@pytest.mark.simulator
def test_contact_pair_events_on_the_simulator():
    sim = resting(device='sim')
    frame = sim.query('contact_pair_events')
    expected = expected_frame(sim, np.zeros(2, np.int64))
    assert frame.generation == expected.generation and frame.dtype == expected.dtype
    bound = 16 * np.finfo(np.float32).eps
    for row, want in zip(frame.events, expected.events, strict=True):
        assert [(event.generation, event.geom, event.phase) for event in row] == \
               [(event.generation, event.geom, event.phase) for event in want]
        np.testing.assert_allclose(np.array([event[3:] for event in row], float).reshape(-1, 3),
                                   np.array([event[3:] for event in want], float).reshape(-1, 3),
                                   rtol=bound, atol=bound)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_contact_pair_events_one_diverged_environment(device):
    """Non-finite forces in one environment hold its open events; the other environment matches the clean answer."""
    sim = resting(device=device)
    first = sim.query('contact_pair_events')
    sim.step()
    clean = sim.query('contact_pair_events', previous=first)
    force = _state.local_force(sim).copy()
    force[0] = np.nan
    broken = sim.query('contact_pair_events', previous=first, local_force=force)
    assert broken.generation == clean.generation and broken.dtype == clean.dtype
    assert broken.events[1] == clean.events[1]
    assert broken.events[0] == first.events[0]
    alone = sim.query('contact_pair_events', local_force=force)
    assert alone.events[0] == ()
    assert alone.events[1] == sim.query('contact_pair_events').events[1]
