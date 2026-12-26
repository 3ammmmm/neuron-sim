# Copyright 2021 DeepMind Technologies Limited
# Copyright 2025 The Newton Developers
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Adapted from https://github.com/google-deepmind/mujoco_warp; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c, mujoco_warp/_src/solver.py (MuJoCo 4.1.0).
# Changes: replay via the scalar reference.
"""Reconstruct CG directions across two accepted steps on the boxstack training model."""
# HZ+ counterfactual adapted from mujoco_warp/_src/solver.py (MuJoCo Warp 4.1.0).

import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.support.cases.cg_direction_cases import DirectionInputs, reference_direction
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments


@pytest.fixture(params=[np.float32, np.float64])
def boxstack(request):
    case = runner.build_case(segments.get('solve_cg'), 'boxstack', str(neuron_sim.asset('boxstack/boxstack.xml')),
                             variant='training', seed=6, group=0, nenv=2, opt={'ls_iterations': 3})
    model = loader.put_model(case.mjm_e).cast(request.param)
    return model, loader.put_data(case.mjm_e, case.inputs, model, request.param)


def _check_direction(actual, expected):
    testing.assert_fields({'qacc': actual}, {'qacc': expected}, 'solve_cg@training', 'boxstack', expected.dtype)


def test_first_direction_has_no_history(boxstack):
    ctx = solve_cg.init(*boxstack)
    assert np.all(np.any(ctx.Mgrad != 0, axis=1))
    np.testing.assert_array_equal(ctx.search, -ctx.Mgrad, strict=True)


def test_signed_direction_after_accepted_steps(boxstack):
    model, data = boxstack
    ctx = solve_cg.init(model, data)
    for _ in range(2):
        search, gradold, mgradold = ctx.search.copy(), ctx.grad.copy(), ctx.Mgrad.copy()
        ctx = solve_cg.iteration(model, data, ctx)
        assert np.all((ctx.alpha > 0) & (ctx.improvement > 0))
        inputs = DirectionInputs(search, ctx.grad, gradold, ctx.Mgrad, mgradold)
        _, beta, expected = reference_direction(inputs)
        _check_direction(ctx.search, expected)
        negative = beta < 0
        assert negative.any() and (beta > 0).any()
        clipped = -ctx.Mgrad + np.maximum(beta, 0)[:, None] * search
        with pytest.raises(AssertionError, match=r'qacc: .* > '):
            _check_direction(clipped[negative], expected[negative])
