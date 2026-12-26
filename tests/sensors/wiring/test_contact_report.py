"""contact_report as a query: the foot contacts of a quadruped batch standing on its terrain.

The helpers here (the standing batch, its feet, the solved frame as a batch object, a field-by-field
comparison of reports) are shared by the other support and wrench query tests.
"""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.support import fixtures

CONTACT = ('overflow_count', 'contact_cand', 'contact_geom', 'contact_pos', 'contact_frame', 'contact_dist',
           'contact_dim', 'contact_friction', 'contact_adhesion', 'efc_active', 'efc_force')
LEGS = ('lower_leg_1to1_front_left', 'lower_leg_1to1_front_right', 'lower_leg_1to1_hind_left',
        'lower_leg_1to1_hind_right')


def standing(device='reference', nenv=3, steps=100, dtype=np.float64):
    """``(mjm, sim)``: the quadruped from its standing keyframe, each environment at another place on the
    terrain, stepped until the feet rest on it and recomputed into one solved frame."""
    mjm = fixtures.model('quadruped')
    sim = Sim(mjm, nenv, device, dtype)
    sim.reset(keyframe=0)
    qpos = sim.read('qpos')['qpos']
    qpos[:, 0] += 0.1 * np.arange(nenv, dtype=dtype)
    sim.reset(keyframe=0, qpos=qpos)
    if steps:
        sim.step(steps)
        sim.forward()
    return mjm, sim


def feet(mjm):
    """The collision geometry ids of the four lower legs, in the order of ``LEGS``."""
    return np.array([np.flatnonzero((mjm.geom_bodyid == mjm.body(name).id) & (mjm.geom_contype != 0))[0]
                     for name in LEGS])


def frame(sim, *names):
    """The current fields ``names`` as a batch object with ``nenv`` and ``dtype``."""
    return SimpleNamespace(nenv=sim._data.nenv, dtype=np.dtype(sim._data.dtype), **sim.read(*names))


def same_report(actual, expected):
    """Two contact reports are equal field by field."""
    assert type(actual) is type(expected)
    for name, value in vars(expected).items():
        assert_array_equal(getattr(actual, name), value)


def test_contact_report_query():
    mjm, sim = standing()
    reference = ops.reference('contact_report')
    data = frame(sim, *CONTACT)
    result = sim.query('contact_report')
    same_report(result, reference(sim._model, data))
    assert np.any(result.count > 0)
    ids = feet(mjm)
    chosen = sim.query('contact_report', geom_ids=ids, capacity=2)
    same_report(chosen, reference(sim._model, data, geom_ids=ids, capacity=2))
    assert chosen.net_force.shape == (data.nenv, len(ids), 3)
