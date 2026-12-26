from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_endpoint_choice import search_endpoint_choice
from neuron_sim.solver.linesearch.solver_linesearch.reference import LSPoint


def _records(nenv):
    """A convex cubic on [0, 8] with distinct curvatures and a minimum at 2."""
    env = np.arange(nenv, dtype=np.float32)

    def point(step):
        alpha = env + step
        cost = step**3 + 3 * step**2 - 24 * step
        return LSPoint(alpha, cost, 3 * step**2 + 6 * step - 24, 6 * step + 6)

    trial = np.resize(np.array([1, 3, 2], np.float32), nenv)
    return tuple(point(step) for step in (np.zeros_like(env), np.full_like(env, 8), trial))


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_replace_endpoint(nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.solver.linesearch import ls_replace_endpoint as _ls_replace_endpoint
    from tests.support import kernel_contract_checks as _testing

    points = _records(nenv)
    records = [np.column_stack(point) for point in points]
    group = (nenv + 127) // 128
    kernel = _ls_replace_endpoint.build(G=group)
    args = [np.pad(record, ((0, 128 * group - nenv), (0, 0))).reshape(shape)
            for record, shape in zip(records, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)

    mask, left, right = outputs
    assert mask.shape == (128, group, 1, 1) and mask.dtype == np.float32
    left_src, right_src = search_endpoint_choice(*points)
    np.testing.assert_array_equal(mask.ravel()[:nenv], left_src == 2)
    sources = np.stack(records)
    for actual, source in ((left, left_src), (right, right_src)):
        assert actual.shape == args[0].shape and actual.dtype == np.float32
        expected = sources[source, np.arange(nenv)]
        np.testing.assert_array_equal(actual.reshape(-1, 4)[:nenv].view(np.uint32), expected.view(np.uint32))


@pytest.mark.compiled
def test_compile_and_capacity():
    from neuron_sim.solver.linesearch import ls_replace_endpoint as _ls_replace_endpoint
    from tests.support import kernel_contract_checks as _testing

    segment = _ls_replace_endpoint.BINDING.segment
    assert _testing.check_compiles(segment, 'constraints') > 0
    for group in (1, 2):
        assert _testing.check_capacity(segment, 'constraints', group) == 84 * group
