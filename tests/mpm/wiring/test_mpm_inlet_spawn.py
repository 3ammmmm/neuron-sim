"""``Options(terms=(ops.Use('mpm_inlet_spawn', ...),))``: inlets fill the free slots after the step.

``record`` and ``layout`` are also used by the other particle source and sink tests.
"""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.wiring._resample import HISTORY
from tests.mpm.wiring.test_advance import DT, _run, _sim, _values

TEMPLATE = dict(particle_mass=(.5,), reference_volume=(.0625,), particle_velocity=[[0, 0, -1]], lame_lambda=(1,),
                shear_modulus=(1,))
SAMPLES = np.array([[[0, .25, .25], [.5, .25, .25]]], np.float32)


def record(frame, rows=None, **given):
    """``Particles`` of a frame read from the MPM solver, history in the columns of ``HISTORY``.

    With ``rows``, the template record of ``rows`` released particles from ``given`` instead.
    """
    Particles = ops.reference('mpm_cell_resample', 'Particles')
    if rows is None:
        mass = frame['particle_mass']
        history = np.stack([frame[name] for name in HISTORY], axis=-1)
        return Particles(frame['particle_position'], frame['particle_velocity'], mass, frame['reference_volume'],
                         np.zeros(mass.shape, np.int32), frame['particle_valid'], frame['deformation_gradient'],
                         frame['affine'], history)
    shape = (2, rows)

    def table(name, tail=(), default=0.):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(given.get(name, default), np.float32), (*shape, *tail)))

    history = np.stack([table(name, default=1. if name in ('volume_ratio', 'plastic_ratio') else 0.)
                        for name in HISTORY], axis=-1)
    return Particles(table('particle_position', (3,)), table('particle_velocity', (3,)), table('particle_mass'),
                     table('reference_volume'), np.zeros(shape, np.int32), np.ones(shape, bool),
                     table('deformation_gradient', (3, 3), np.eye(3)), table('affine', (3, 3)), history)


def layout():
    return Layout(2, 3, (3, 2, 2), 8, np.float32)


def test_mpm_inlet_spawn_after_term():
    values = _values()
    plain = _run(values)
    sim = _sim()
    term = ops.Use('mpm_inlet_spawn', mass_rate=(16,), template=TEMPLATE, samples=SAMPLES)
    sim.attach(ns.mpm.Options(state=values, terms=(term,)))
    sim.step()
    result = sim.solver('mpm').read()
    State, Inlets = (ops.reference('mpm_inlet_spawn', name) for name in ('State', 'Inlets'))
    expected = ops.reference('mpm_inlet_spawn')(
        layout(), State(record(plain), np.zeros((2, 1), np.float32), np.zeros((2, 1), np.int64)),
        Inlets(np.full((2, 1), 16, np.float32), record(None, 1, **TEMPLATE), np.broadcast_to(SAMPLES, (2, 1, 2, 3))),
        np.full(2, DT))
    assert_array_equal(expected.count, [[1], [1]])
    particles = expected.state.particles
    for name in ('particle_position', 'particle_velocity', 'particle_mass', 'particle_valid'):
        assert_array_equal(result[name], getattr(particles, name), err_msg=name)
    assert_array_equal(result['reference_volume'], particles.volume)
    assert_array_equal(result['inlet_remaining'], expected.state.remaining)
    assert_array_equal(result['inlet_cursor'], expected.state.cursor.astype(np.int32))
    assert_array_equal(result['particle_id'], [[40, 19, 41]] * 2)
