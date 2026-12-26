"""``Options(terms=(ops.Use('mpm_recirculation', ...),))``: particles leaving a face queue for a paired face."""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from tests.mpm.wiring.test_advance import _run, _sim, _values
from tests.mpm.wiring.test_mpm_inlet_spawn import layout, record
from tests.mpm.wiring.test_mpm_open_port import BOUNDS

INLET = np.array([-1, 0, -1, -1, -1, -1], np.int32)
DELAY = np.array([0, 1, 0, 0, 0, 0], np.int64)
ORIGIN = np.zeros((6, 3), np.float32)
ORIGIN[0, 0], ORIGIN[1, 0] = -.5, .5
BASIS = np.broadcast_to(np.eye(3, dtype=np.float32), (6, 3, 3))
VELOCITY = np.zeros((6, 3), np.float32)


def test_mpm_recirculation_after_term():
    values = _values()
    plain = _run(values)
    sim = _sim()
    term = ops.Use('mpm_recirculation', bounds=BOUNDS, inlet=INLET, delay=DELAY, origin=ORIGIN, basis=BASIS,
                   velocity=VELOCITY, capacity=2)
    sim.attach(ns.mpm.Options(state={name: value.copy() for name, value in values.items()}, terms=(term,)))
    sim.step()
    result = sim.solver('mpm').read()
    step = np.rint(np.broadcast_to(sim.read('time')['time'], (2,)) / np.float64(np.float32(.0625))).astype(np.int64)
    loop = ops.reference('mpm_recirculation')
    Particles = ops.reference('mpm_cell_resample', 'Particles')
    particles = record(plain)
    empty = Particles(*(np.zeros((2, 2, *field.shape[2:]), field.dtype) for field in particles))
    queue = ops.reference('mpm_recirculation', 'Queue')(
        empty, np.zeros((2, 2, 0), np.float32), np.full((2, 2), -1, np.int64), np.full((2, 2), -1, np.int64),
        np.full((2, 2), -1, np.int32), np.full((2, 2), -1, np.int32), np.zeros((2, 2, 3), np.float32))
    domain = ops.reference('mpm_open_port', 'State')(
        particles, np.zeros((2, 3, 0), np.float32), np.zeros((2, 3), np.int64), np.full(2, -1, np.int64))
    identity = np.where(particles.particle_valid, values['particle_id'], -1).astype(np.int64)
    ports = ops.reference('mpm_recirculation', 'Ports')(
        np.broadcast_to(INLET, (2, 6)), np.broadcast_to(DELAY, (2, 6)), np.broadcast_to(ORIGIN, (2, 6, 3)),
        np.broadcast_to(BASIS, (2, 6, 3, 3)), np.broadcast_to(VELOCITY, (2, 6, 3)))
    expected = loop(layout(), ops.reference('mpm_recirculation', 'State')(domain, identity, queue),
                    values['particle_position'], np.broadcast_to(BOUNDS, (2, 2, 3)), ports, step)
    assert (expected.exit_face >= 0).any()
    state = expected.state
    assert state.queue.particles.particle_valid.any()
    for name in ('particle_position', 'particle_velocity', 'particle_valid'):
        assert_array_equal(result[name], getattr(state.domain.particles, name), err_msg=name)
    assert_array_equal(result['particle_id'], np.where(state.domain.particles.particle_valid, state.identity, -1))
    assert_array_equal(result['recirculation_valid'], state.queue.particles.particle_valid)
    assert_array_equal(result['recirculation_position'], state.queue.particles.particle_position)
    assert_array_equal(result['recirculation_identity'], state.queue.identity.astype(np.int32))
    assert_array_equal(result['recirculation_due'], state.queue.due.astype(np.int32))
