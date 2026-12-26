"""Two consecutive MuJoCo C steps from the boxstack inputs."""

import copy
from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild

BOXSTACK_CASES = tuple(recipe for recipe in CASES if recipe.xml == 'boxstack/boxstack.xml')


@dataclass
class ContactStep:
    ncon: int
    nefc: int
    active_geom_pairs: np.ndarray
    post: dict[str, np.ndarray]


def _active_pairs(data):
    return data.contact.geom[data.contact.efc_address >= 0]


def _state(data):
    return {name: np.stack([getattr(data, name)]) for name in ('qpos', 'qvel', 'act', 'time')}


def boxstack_contact_trace(recipe=BOXSTACK_CASES[0]):
    """Return (model, untouched initial MjData, steps); post fields have one environment."""
    model, initial = rebuild(recipe)
    live = copy.copy(initial)
    steps = []
    for _ in range(2):
        before, = testing.staged(model, [live], 'mj_forward')
        mujoco.mj_step(model, live)
        assert not before.warning.number.any() and not live.warning.number.any()
        steps.append(ContactStep(before.ncon, before.nefc, _active_pairs(before), _state(live)))
    return model, initial, tuple(steps)


@pytest.fixture(params=BOXSTACK_CASES, ids=lambda recipe: recipe.label())
def recipe(request):
    return request.param


def test_initial_contact_affects_velocity(recipe):
    _, initial, steps = boxstack_contact_trace(recipe)
    first = steps[0]
    assert first.ncon > 0 and first.nefc > 0 and len(first.active_geom_pairs) > 0
    np.testing.assert_array_equal(first.active_geom_pairs, _active_pairs(initial))

    model, without = rebuild(recipe)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    mujoco.mj_step(model, without)
    assert without.ncon == 0 and not without.warning.number.any()
    velocity, = first.post['qvel']
    assert np.any((velocity != initial.qvel) & (velocity != without.qvel))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_independent_replay(recipe, dtype):
    model, initial, steps = boxstack_contact_trace(recipe)
    replay_model, live = rebuild(recipe)
    assert model is not replay_model and model.opt.solver == replay_model.opt.solver == recipe.solver
    for field in ('time', 'qpos', 'qvel', 'qacc_warmstart', 'act', 'ctrl', 'qfrc_applied', 'xfrc_applied'):
        np.testing.assert_array_equal(getattr(initial, field), getattr(live, field), err_msg=field)
    assert len(steps) >= 2
    host_model = loader.put_model(replay_model).cast(dtype)
    for expected in steps:
        start = live.time
        mujoco.mj_step(replay_model, live)
        assert not live.warning.number.any() and live.time == start + replay_model.opt.timestep
        assert (live.ncon, live.nefc) == (expected.ncon, expected.nefc)
        np.testing.assert_array_equal(_active_pairs(live), expected.active_geom_pairs)
        actual = loader.put_data(replay_model, [live], host_model, dtype=dtype)
        testing.assert_fields({name: getattr(actual, name) for name in expected.post},
                              expected.post, 'step', 'boxstack', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_previous_velocity_is_not_next_velocity(recipe, dtype):
    _, _, steps = boxstack_contact_trace(recipe)
    previous, following = steps
    wrong = {name: value.astype(dtype) for name, value in following.post.items()}
    wrong['qvel'] = previous.post['qvel'].astype(dtype)
    with pytest.raises(AssertionError, match='qvel:'):
        testing.assert_fields(wrong, following.post, 'step', 'boxstack', dtype=dtype)
