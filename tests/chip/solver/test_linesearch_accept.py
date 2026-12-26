"""Finite-budget primal search on one Trainium core."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.solver.linesearch.test_solver_linesearch import KEY, check_updates
from tests.support.mujoco_reference import metrics

pytestmark = pytest.mark.chip

TOLS = metrics.Tolerances.load()
LANES = ('stationary', 'early', 'idle', 'friction')


def diagnostic_kernel(model):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search
    prepare, emit = search._prepare, search.emit_linesearch
    probes = {}

    def observe(arena, *args):
        evaluate = prepare(arena, *args)

        def record(alpha):
            point = evaluate(alpha)
            index = len(probes) // 2
            for name, value in zip(('alpha', 'delta'), point[:2], strict=True):
                tile = arena.cx.temp(1, 1)
                arena.cx.issue('copy', tile, value.tile)
                probes[f'{name}_{index}'] = tile
            return point

        return record

    def traced(*args, **kwargs):
        outputs = emit(*args, **kwargs)
        return outputs | probes

    with patch.object(search, '_prepare', observe), patch.object(search, 'emit_linesearch', traced):
        kernel = search._build(model, 1, diagnostics=True)
    return replace(kernel, segment=kernel.segment + '_trace')


def batch(witness, count):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search
    mjm = witness.mjm
    loaded = mujoco.MjData(mjm)
    loaded.qfrc_applied[:] = 2
    loaded, = testing.staged(mjm, [loaded], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    lanes = np.resize(LANES, count)
    lanes[-1] = 'friction'
    sources = [loaded if lane in ('stationary', 'early') else witness.source for lane in lanes]
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, sources, model, np.float32)
    start = data.qacc_smooth.copy()
    start[lanes == 'stationary'] -= 1
    direction = np.full_like(start, witness.search.item())
    direction[lanes == 'idle'] = 0
    ctx = replace(init_context(model, data, start), search=direction)
    return SimpleNamespace(model=model, data=data, ctx=ctx, sources=sources, lanes=lanes, witness=witness,
                           public=search.build(model), trace=diagnostic_kernel(model))


def launch(case, kernel):
    from neuron_sim.runtime import device as _device
    count = case.data.nenv
    fields = {name: getattr(case.ctx, name) if hasattr(case.ctx, name) else getattr(case.data, name)
              for name in kernel.input_names}
    inputs = SimpleNamespace(nenv=count, **fields)
    resident = _device.DeviceData(count, np.float32, {}, {}, {})
    for name in set(kernel.input_names + kernel.output_names):
        resident.fields[name] = (fields[name].shape[1:], fields[name].dtype) if name in fields else ((), np.dtype('f4'))
        resident.tensors[name] = []
    for arrays in kernel.batches(inputs):
        for name, array in zip(kernel.input_names, arrays, strict=True):
            shape, _ = resident.fields[name]
            resident.tensors[name].append(_device._upload_batch(array.reshape(128, *shape), name, None))
        for name in set(kernel.output_names) - fields.keys():
            resident.tensors[name].append(None)
    launches = []
    _device._launch(case.model, resident, kernel, launches)
    assert [item['nenv'] for item in launches] == ([128] if count == 128 else [128, 1])
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in launches)
    assert resident.written == set(kernel.output_names)
    result = {name: _device.read_field(resident, name) for name in kernel.output_names}
    assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in result.values())
    return result, launches


def score(case, actual, env):
    ctx, source, mjm = case.ctx, case.sources[env], case.witness.mjm
    results = metrics.check_line_search(mjm, source, ctx.qacc[env], ctx.search[env], actual.alpha[env],
                                        actual.improvement[env], KEY, TOLS, 'kernel')
    results += check_updates(metrics, mjm, source, case.model, case.data, ctx, actual, env)
    assert all(item.ok for item in results), [item.line() for item in results if not item.ok]
    return results


def verify(case, outputs):
    from tests.support import kernel_contract_checks as _testing
    witness = case.witness
    actual = SimpleNamespace(**outputs)
    expected = {'stationary': [(0., 0.), (0., 0.)], 'early': [(0., 0.), (1., -.5)], 'idle': [],
                'friction': [point.probe[:2] for point in witness.evaluations]}
    indices = dict(stationary=0, early=1, idle=0, friction=witness.evaluations.index(witness.accepted))
    report = {}
    for lane, history in expected.items():
        rows = np.flatnonzero(case.lanes == lane)
        chosen = indices[lane]
        np.testing.assert_array_equal(actual.neval[rows], len(history))
        np.testing.assert_array_equal(actual.source_index[rows], chosen)
        for index, (alpha, delta) in enumerate(history):
            got = dict(ls_step=outputs[f'alpha_{index}'][rows], ls_improvement=-outputs[f'delta_{index}'][rows])
            want = dict(ls_step=np.full(rows.size, alpha, np.float32),
                        ls_improvement=np.full(rows.size, -delta, np.float32))
            _testing.assert_kernel_fields(KEY, '*', got, want)
        if chosen:
            np.testing.assert_array_equal(actual.alpha[rows], outputs[f'alpha_{chosen}'][rows])
            np.testing.assert_array_equal(actual.improvement[rows], -outputs[f'delta_{chosen}'][rows])
        else:
            np.testing.assert_array_equal(actual.alpha[rows], 0.)
            np.testing.assert_array_equal(actual.improvement[rows], 0.)
            for name in ('qacc', 'Ma', 'Jaref'):
                np.testing.assert_array_equal(outputs[name][rows], getattr(case.ctx, name)[rows])
        errors = {}
        for env in rows:
            for item in score(case, actual, env):
                errors[item.field] = max(errors.get(item.field, 0.), float(item.err))
        alpha, delta = history[chosen] if history else (0., 0.)
        absolute = dict(alpha=float(abs(actual.alpha[rows].astype(float) - alpha).max()),
                        improvement=float(abs(actual.improvement[rows].astype(float) + delta).max()))
        first = rows[0]
        last = len(history) - 1
        report[lane] = dict(count=len(rows), neval=int(actual.neval[first]),
                            source_index=int(actual.source_index[first]),
                            accepted={name: float(outputs[name][first].item()) for name in case.public.writes},
                            last_trial=None if not history else dict(alpha=float(outputs[f'alpha_{last}'][first]),
                                                                     delta=float(outputs[f'delta_{last}'][first])),
                            max_abs_errors=absolute, max_scaled_errors=errors)
    return report


def sequence(count):
    cases = {budget: batch(accepted_budget_witness(budget), count) for budget in (4, 2, 3)}
    runs = []
    for budget in (4, 3, 2, 4):
        case = cases[budget]
        public, launches = launch(case, case.public)
        outputs, diagnostics = launch(case, case.trace)
        for name, value in public.items():
            np.testing.assert_array_equal(value, outputs[name], strict=True)
        report = dict(nenv=count, budget=budget, launches=launches + diagnostics, scenarios=verify(case, outputs))
        runs.append((case, outputs, report))
    return runs


@pytest.fixture(scope='module', params=[128, 129])
def runs(request):
    return sequence(request.param)


@pytest.mark.parametrize('position', [0, 1, 2], ids=['budget4', 'budget3', 'budget2'])
def test_budget(runs, position):
    case, outputs, _ = runs[position]
    moving = case.lanes == 'friction'
    last = len(case.witness.evaluations) - 1
    if case.witness.accepted is case.witness.last_trial:
        np.testing.assert_array_equal(outputs['alpha'][moving], outputs[f'alpha_{last}'][moving])
    else:
        assert np.all(outputs['alpha'][moving] != outputs[f'alpha_{last}'][moving])
        assert np.all(outputs['improvement'][moving] > -outputs[f'delta_{last}'][moving])


def test_restore(runs):
    original, shorter, rejected, restored = [outputs for _, outputs, _ in runs]
    assert not np.array_equal(original['alpha'], rejected['alpha'])
    assert not np.array_equal(original['neval'], shorter['neval'])
    for name, value in original.items():
        assert value.tobytes() == restored[name].tobytes(), name


@pytest.mark.parametrize('position', [0, 2], ids=['budget4', 'budget2'])
def test_last_trial_rejected(runs, position):
    case, outputs, _ = runs[position]
    env = np.flatnonzero(case.lanes == 'friction')[-1]
    last = int(outputs['neval'][env]) - 1
    wrong = SimpleNamespace(**{name: value.copy() for name, value in outputs.items()})
    wrong.alpha[env] = outputs[f'alpha_{last}'][env]
    wrong.improvement[env] = -outputs[f'delta_{last}'][env]
    for name in ('qacc', 'Ma', 'Jaref'):
        getattr(wrong, name)[env] = getattr(case.ctx, name)[env] + wrong.alpha[env] * case.ctx.search[env]
    with pytest.raises(AssertionError, match='ls_step'):
        score(case, wrong, env)
