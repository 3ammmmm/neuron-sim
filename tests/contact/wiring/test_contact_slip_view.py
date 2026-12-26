"""contact_slip_view as a query: contact motion and friction work of the solved contact slots of a simulation."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.contact.wiring import _state, nonconvex_mesh
from neuron_sim.contact.wiring import contact_slip_view as wiring
from tests.contact.wiring.test_contact_pair_events import resting

FIELDS = ('contact_cand', 'contact_geom', 'contact_pos', 'contact_frame', 'cvel', 'subtree_com')


def expected_view(sim, generation, previous=None, reset=None):
    data, geom_bodyid = wiring._inputs(sim)
    return ops.reference('contact_slip_view')(sim._model, data, _state.local_force(sim), sim._model.opt.timestep,
                                              generation, previous=previous, reset=reset, geom_bodyid=geom_bodyid)


def same(actual, expected, bound=0.):
    """Compare every array of two views (pairs included), exactly or within ``bound`` relative error."""
    for value, truth in zip((*actual[:-1], *actual.pairs), (*expected[:-1], *expected.pairs), strict=True):
        assert value.shape == truth.shape and value.dtype == truth.dtype
        if bound and truth.dtype.kind == 'f':
            np.testing.assert_allclose(value, truth, rtol=bound, atol=bound)
        else:
            np.testing.assert_array_equal(value, truth)


def test_contact_slip_view_follows_the_slots():
    sim = resting()
    generation = np.zeros(2, np.int64)
    first = sim.query('contact_slip_view')
    same(first, expected_view(sim, generation))
    assert first.active.any(axis=1).all()
    np.testing.assert_array_equal(first.active, sim.read('contact_cand')['contact_cand'] >= 0)

    sim.step()
    second = sim.query('contact_slip_view', previous=first.pairs)
    same(second, expected_view(sim, generation, first.pairs))
    assert (second.pairs.count > 0).any()

    reset = np.array([True, False])
    third = sim.query('contact_slip_view', previous=second.pairs, reset=reset)
    same(third, expected_view(sim, generation, second.pairs, reset))


@pytest.mark.simulator
def test_contact_slip_view_on_the_simulator():
    sim = resting(device='sim')
    view = sim.query('contact_slip_view')
    same(view, expected_view(sim, np.zeros(2, np.int64)), 16 * np.finfo(np.float32).eps)


def test_contact_slip_view_names_source_geoms():
    """On a Sim with decomposed meshes the pair keys name MJCF geoms: every contact of the ball (MJCF geom 1)
    with any piece of the groove (MJCF geom 0) adds to one key per environment, and the history carries over."""
    pytest.importorskip('scipy')
    from tests.contact.wiring.test_nonconvex_contacts import ball_resting_on_the_groove

    sim = ball_resting_on_the_groove()
    generation = np.zeros(sim.nenv, np.int64)
    stored = _state.raw(sim, 'contact_geom')['contact_geom']
    first = sim.query('contact_slip_view')
    same(first, expected_view(sim, generation))
    assert first.active.any(axis=1).all()
    # the step keeps piece ids (the ball is model geom 3); the keys are MJCF ids
    assert (stored[first.active] == 3).any(axis=1).all()
    np.testing.assert_array_equal(first.pairs.key[:, 1:], np.broadcast_to([0, 1], (sim.nenv, 2)))
    np.testing.assert_array_equal(first.pairs.key[:, 0], np.arange(sim.nenv))
    np.testing.assert_array_equal(first.pairs.count, first.active.sum(axis=1))
    np.testing.assert_array_equal(nonconvex_mesh.source_bodies(sim._model), [0, 1])

    sim.step()
    second = sim.query('contact_slip_view', previous=first.pairs)
    same(second, expected_view(sim, generation, first.pairs))
    np.testing.assert_array_equal(second.pairs.key, first.pairs.key)
    np.testing.assert_array_equal(second.pairs.count, second.active.sum(axis=1))
    dt = second.pairs.work.dtype.type(sim._model.opt.timestep)
    np.testing.assert_allclose(second.pairs.work, first.pairs.work + second.pairs.power * dt, rtol=1e-6, atol=1e-12)


def _rows(pairs, env):
    keep = pairs.key[:, 0] == env
    return tuple(np.asarray(field)[keep] for field in pairs[1:])


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_contact_slip_view_one_diverged_environment(device):
    """Non-finite inputs in one environment hold it (inactive, zero, history carried); the other environment
    matches the clean answer, on every device and for the reference called directly."""
    sim = resting(device=device)
    first = sim.query('contact_slip_view')
    sim.step()
    clean = sim.query('contact_slip_view', previous=first.pairs)
    force = _state.local_force(sim).copy()
    force[0] = np.nan
    broken = sim.query('contact_slip_view', previous=first.pairs, local_force=force)
    for value, truth in zip(broken[:-1], clean[:-1], strict=True):
        np.testing.assert_array_equal(value[1], truth[1])
        assert not np.any(value[0])
    for value, truth in zip(_rows(broken.pairs, 1), _rows(clean.pairs, 1), strict=True):
        np.testing.assert_array_equal(value, truth)
    held = first.pairs.count > 0
    for value, truth in zip(_rows(broken.pairs, 0), _rows(first.pairs._replace(
            key=first.pairs.key[held], count=first.pairs.count[held], power=first.pairs.power[held],
            work=first.pairs.work[held]), 0), strict=True):
        np.testing.assert_array_equal(value, truth)
    np.testing.assert_array_equal(broken.pairs.generation, clean.pairs.generation)

    if device == 'reference':
        data, geom_bodyid = wiring._inputs(sim)
        direct = ops.reference('contact_slip_view')(sim._model, data, force, sim._model.opt.timestep,
                                                    np.zeros(2, np.int64), previous=first.pairs,
                                                    geom_bodyid=geom_bodyid)
        same(direct, broken)
