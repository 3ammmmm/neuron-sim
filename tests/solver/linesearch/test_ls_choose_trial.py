from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.linesearch_trial_choice import trial_choice

BASE = dict(lo=-4, hi=8, alpha_l=-0., alpha_r=6, secant=3, mid=2, deriv_l=-2, deriv_r=4,
            tried_l=False, tried_r=False, tier=0, denom=1.)
CASES = (
    ({}, 'alpha_l'),
    ({'deriv_r': 1}, 'alpha_r'),
    ({'alpha_l': -5, 'alpha_r': 9}, 'secant'),
    ({'tier': 2}, 'mid'),
    ({'alpha_l': -4}, 'alpha_r'),
    ({'alpha_r': 8, 'tried_l': True}, 'secant'),
    ({'deriv_l': -4}, 'alpha_l'),
    ({'alpha_l': 8, 'alpha_r': -4, 'denom': -1}, 'mid'),
    ({'tier': 1, 'denom': 1e-15}, 'mid'),
    ({'tier': 1, 'denom': np.nextafter(np.float32(1e-15), np.float32(1))}, 'secant'),
    ({'tier': 1, 'secant': -4}, 'mid'),
    ({'tier': 1, 'secant': 8}, 'mid'),
    ({'tier': 1}, 'secant'),
    ({'tried_l': True, 'tried_r': True}, 'secant'),
    ({'tried_r': True, 'deriv_l': -8}, 'alpha_l'),
)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_next_trial(level, nenv, tmp_path, monkeypatch):
    from neuron_sim.solver.linesearch import ls_choose_trial as segment
    from tests.support import kernel_contract_checks as _testing

    cases = [CASES[index % len(CASES)] for index in range(nenv)]
    rows = [BASE | changes for changes, _ in cases]
    dtypes = dict(tier=np.int32, tried_r=np.bool_, tried_l=np.bool_)
    fields = {key: np.array([row[key] for row in rows], dtype=dtypes.get(key, np.float32)) for key in BASE}
    offsets = 16 * (np.arange(nenv) // len(CASES)).astype(np.float32)
    for key in ('lo', 'hi', 'alpha_l', 'alpha_r', 'secant', 'mid'):
        fields[key][offsets != 0] += offsets[offsets != 0]
    _, expected = trial_choice(**fields)
    by_source = np.array([fields[name][index] for index, (_, name) in enumerate(cases)])
    np.testing.assert_array_equal(expected.view(np.uint32), by_source.view(np.uint32))

    group = (nenv + 127) // 128
    shape = (128, group, 1, 1)
    args = [np.pad(fields[key].astype(np.float32), (0, 128 * group - nenv), mode='edge').reshape(shape)
            for key in BASE]
    if level == 'nki':
        with _testing.simulator_only():
            actual = segment.build(G=group).simulate_batch(*args)
    else:
        from tests.support.compiled import compile_trn2

        neff, actual = compile_trn2(segment.build(G=group).function, *args, artifacts_dir=str(tmp_path),
                                    simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert actual.shape == shape and actual.dtype == np.float32
    np.testing.assert_array_equal(actual.ravel()[:nenv].view(np.uint32), expected.view(np.uint32))


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch import ls_choose_trial as segment
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(segment.BINDING.segment, 'constraints') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity(segment.BINDING.segment, 'constraints', group) > 0
