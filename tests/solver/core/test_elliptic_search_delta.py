# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Ported from MuJoCo 4.1.0 src/engine/{engine_solver,engine_core_constraint}.c: double endpoint reference.
from typing import NamedTuple

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import Data, Model


class SearchTrial(NamedTuple):
    model: Model
    data: Data
    start: np.ndarray
    direction: np.ndarray
    step: float
    delta: np.ndarray
    start_force: np.ndarray
    end_force: np.ndarray


def _middle_endpoint(residual, friction, mu, weight):
    normal = mu * residual[:, 0]
    tangent = friction * residual[:, 1:]
    length = np.linalg.norm(tangent, axis=1)
    assert np.all((length > 0) & (normal < mu * length) & (mu * normal + length > 0))
    gap = normal - mu * length
    dm = weight / (mu**2 * (1 + mu**2))
    normal_force = -dm * mu * gap
    force = np.column_stack((normal_force, -(normal_force / length)[:, None] * tangent * friction))
    return 0.5 * dm * gap**2, force


def elliptic_search_trial(dtype, direction_sign, step):
    """Return a one-slide, unit-mass trial and its float64 total cost(end) - cost(start)."""
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic" gravity="0 0 0" impratio="1"/>
        <worldbody><geom type="plane" size="1 1 1"/><body pos="0 0 .09"><joint type="slide" axis="1 0 0"/>
        <geom size=".1" mass="1"/></body></worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 1 and source.contact.dim[0] == source.nefc == 3
    residual = np.array([[-2., 12., 64.], [-2., 12., -48.]])
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(residual), model, dtype).replace(efc_aref=-residual.astype(dtype))
    start = np.zeros_like(data.qacc)
    direction = np.full_like(start, 32 * direction_sign)
    displacement = step * direction.astype(np.float64)
    reference_args = source.contact.friction[0, :2], source.contact.mu[0], source.efc_D[0]
    start_cost, start_force = _middle_endpoint(residual, *reference_args)
    end_cost, end_force = _middle_endpoint(residual + displacement * source.efc_J, *reference_args)
    delta = end_cost - start_cost + 0.5 * displacement[:, 0]**2
    return SearchTrial(model, data, start, direction, step, delta, start_force, end_force)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction_sign,step', [(1, 0.), (1, 0.5), (-1, 0.5)], ids=['zero', 'forward', 'reverse'])
def test_elliptic_search_delta(dtype, direction_sign, step):
    trial = elliptic_search_trial(dtype, direction_sign, step)
    end = trial.start + trial.step * trial.direction
    first = init_context(trial.model, trial.data, trial.start)
    last = init_context(trial.model, trial.data, end)
    np.testing.assert_array_equal(first.Jaref[:, 0], last.Jaref[:, 0])
    delta = last.cost - first.cost
    for actual, expected, field in ((first.efc_force, trial.start_force, 'efc_force'),
                                    (last.efc_force, trial.end_force, 'efc_force'),
                                    (delta, trial.delta, 'solver_cost')):
        assert_fields({field: actual}, {field: expected}, 'solve_newton@training', dtype=dtype)
    np.testing.assert_array_equal(np.sign(delta), np.sign(trial.delta))
    if step == 0:
        np.testing.assert_array_equal(trial.delta, 0)
    else:
        assert trial.delta.min() < 0 < trial.delta.max()
        jacobian = trial.data.efc_J.copy()
        jacobian[:, 1:] = 0
        frozen = init_context(trial.model, trial.data.replace(efc_J=jacobian), end)
        np.testing.assert_array_equal(frozen.efc_force, first.efc_force)
        np.testing.assert_array_equal(frozen.cost - first.cost, frozen.gauss - first.gauss)
        assert np.all(frozen.cost - first.cost != trial.delta)
