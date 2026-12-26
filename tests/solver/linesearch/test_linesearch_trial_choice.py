import numpy as np
import pytest

from neuron_sim.solver.linesearch.linesearch_trial_choice import trial_choice

# Columns 0..3 in the source contract; expected names below are hand-traced from
# engine_solver.c:3742-3787 and primalSecantAlpha at 3649-3662, not from the NumPy reference.
CANDIDATES = ('alpha_l', 'alpha_r', 'secant', 'mid')
DEFAULT = dict(lo=-2, hi=6, alpha_l=-0.0, alpha_r=5, secant=1, mid=2,
               deriv_l=-1, deriv_r=3, tried_l=False, tried_r=False, tier=0, denom=4)
CASES = (
    ('left-shallower', {}, 'alpha_l'),
    ('right-shallower', dict(deriv_l=-4), 'alpha_r'),
    ('slope-tie-left', dict(deriv_l=-3), 'alpha_l'),
    ('left-tried', dict(tried_l=True), 'alpha_r'),
    ('right-tried', dict(tried_r=True, deriv_l=-4), 'alpha_l'),
    ('left-at-lo', dict(alpha_l=-2), 'alpha_r'),
    ('left-at-hi', dict(alpha_l=6), 'alpha_r'),
    ('right-at-lo', dict(alpha_r=-2, tried_l=True), 'secant'),
    ('right-at-hi', dict(alpha_r=6, tried_l=True), 'secant'),
    ('both-tried', dict(tried_l=True, tried_r=True), 'secant'),
    ('fall-through-twice', dict(alpha_l=-3, alpha_r=7, denom=0), 'mid'),
    ('secant-tier', dict(tier=1), 'secant'),
    ('secant-denom-equal', dict(tier=1, denom=1e-15), 'mid'),
    ('secant-denom-above', dict(tier=1, denom=1.01e-15), 'secant'),
    ('secant-at-lo', dict(tier=1, secant=-2), 'mid'),
    ('secant-at-hi', dict(tier=1, secant=6), 'mid'),
    ('midpoint-tier', dict(tier=2), 'mid'),
)


def check_choices(cases, dtype):
    rows = [DEFAULT | changes for _, changes, _ in cases]
    types = dict(tier=np.int32, tried_l=np.bool_, tried_r=np.bool_)
    inputs = {key: np.array([row[key] for row in rows], dtype=types.get(key, dtype)) for key in DEFAULT}
    names = [name for _, _, name in cases]
    expected = np.array([inputs[name][index] for index, name in enumerate(names)], dtype=dtype)
    assert all(len({row[name] for name in CANDIDATES}) == 4 for row in rows)

    source, alpha = trial_choice(**inputs)
    np.testing.assert_array_equal(source, [CANDIDATES.index(name) for name in names])
    assert alpha.dtype == dtype
    bits = np.uint32 if dtype == np.float32 else np.uint64
    np.testing.assert_array_equal(alpha.view(bits), expected.view(bits))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', CASES, ids=[case[0] for case in CASES])
def test_single_choice(case, dtype):
    check_choices([case], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cases', [CASES, CASES[::-1]], ids=['forward', 'reversed'])
def test_mixed_choices(cases, dtype):
    check_choices(cases, dtype)
