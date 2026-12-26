"""``Options(terms=(ops.Use('mpm_open_port', ...),))``: particles leave and enter through open box faces."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import _run, _sim, _values
from tests.mpm.wiring.test_mpm_inlet_spawn import layout, record

BOUNDS = np.array([[-.5, 0, -.25], [.5, .5, .75]], np.float32)
TEMPLATE = dict(particle_position=[[.25, .25, .25]], particle_mass=(.5,), reference_volume=(.0625,),
                particle_velocity=[[-1, 0, 0]])


def test_mpm_open_port_after_term():
    values = _values()
    plain = _run(values)
    sim = _sim()
    term = ops.Use('mpm_open_port', bounds=BOUNDS, opened=np.ones(6, bool), template=TEMPLATE, face=(1,), count=(1,))
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()}, terms=(term,)))
    sim.step()
    result = sim.solver('mpm').read()
    step = np.rint(np.broadcast_to(sim.read('time')['time'], (2,)) / np.float64(np.float32(.0625))).astype(np.int64)
    State, Requests = (ops.reference('mpm_open_port', name) for name in ('State', 'Requests'))
    expected = ops.reference('mpm_open_port')(
        layout(), State(record(plain), np.zeros((2, 3, 0), np.float32), np.zeros((2, 3), np.int64),
                        np.full(2, -1, np.int64)),
        values['particle_position'], np.broadcast_to(BOUNDS, (2, 2, 3)), np.ones((2, 6), bool),
        Requests(record(None, 1, **TEMPLATE), np.zeros((2, 1, 0), np.float32), np.ones((2, 1), np.int32),
                 np.ones((2, 1), np.int64)), step)
    assert (expected.exit_face >= 0).any() and (expected.entry_request >= 0).any()
    particles = expected.state.particles
    for name in ('particle_position', 'particle_velocity', 'particle_mass', 'particle_valid'):
        assert_array_equal(result[name], getattr(particles, name), err_msg=name)
    assert_array_equal(result['port_start_position'], particles.particle_position)
    assert_array_equal(result['port_generation'], expected.state.generation.astype(np.int32))
    assert_array_equal(result['port_last_step'], step.astype(np.int32))
    assert_array_equal(result['port_remaining'], expected.remaining.astype(np.int32))


def test_mpm_open_port_with_recirculation_refused():
    sim = _sim()
    port = ops.Use('mpm_open_port', bounds=BOUNDS, opened=np.ones(6, bool), template=TEMPLATE, face=(1,), count=(1,))
    loop = ops.Use('mpm_recirculation', bounds=BOUNDS, inlet=np.full(6, -1), delay=np.zeros(6),
                   origin=np.zeros((6, 3)), basis=np.broadcast_to(np.eye(3), (6, 3, 3)), velocity=np.zeros((6, 3)),
                   capacity=2)
    with pytest.raises(ValueError, match='select one'):
        sim.attach(ns.mpm.Options(state=_values(), terms=(port, loop)))
    # The refusal sees every spelling ops.get accepts.
    spelled = ops.Use('mpm.mpm_recirculation', **loop.options())
    with pytest.raises(ValueError, match='select one'):
        _sim().attach(ns.mpm.Options(state=_values(), terms=(port, spelled)))
