"""Mixed three-probe search, resident record selection and round writeback on trn2."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.chip.solver import test_solver_linesearch as reference

pytestmark = pytest.mark.chip

KINDS = ('zero', 'positive', 'rollback')
COUNT = 132


def recorded_search(model):
    import nki.language as nl

    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as search

    prepare, emit = search._prepare, search.emit_linesearch
    bank = {}

    def observe(arena, model, fields, jv, mv):
        evaluate = prepare(arena, model, fields, jv, mv)
        context = arena.cx
        rows = fields['Jaref'].tile.shape[0]
        for name in ('alpha_records', 'delta_records', 'cost_records', 'efc_force_records'):
            bank[name] = context.temp(3 * (rows if name == 'efc_force_records' else 1), 1)
        indices = iter(range(3))
        inputs = {name: value.tile for name, value in fields.items()}

        def record(alpha):
            point = evaluate(alpha)
            index = next(indices)
            mark = len(arena.temps)
            qacc = fields['qacc'] + fields['search'] * alpha
            ma = fields['Ma'] + mv * alpha
            residual = fields['Jaref'] + jv * alpha
            trial = _solver.emit_update_constraint(
                context, model, dict(inputs, qacc=qacc.tile, qacc_smooth=inputs['qfrc_smooth']),
                residual.tile, ma.tile, inputs['fri'])
            values = (point[0].tile, point[1].tile, trial['cost'], trial['efc_force'])
            for name, value in zip(bank, values, strict=True):
                size = value.shape[0]
                context.issue('copy', bank[name].rows(index * size, size), value)
            for tile in trial.values():
                context.release(tile)
            arena.trim(mark)
            return point

        return record

    def traced(context, *args, **kwargs):
        result = emit(context, *args, **kwargs)
        index = context.temp(1, 1, nl.int32)
        context.issue('copy', index, result['source_index'])
        return dict(result, record_index=index, **bank)

    with patch.object(search, '_prepare', observe), patch.object(search, 'emit_linesearch', traced):
        kernel = search._build(model, 1, diagnostics=True)
    return replace(kernel, segment='zero_step_search')


def pipeline(model):
    from neuron_sim.solver.linesearch import accepted_trace_record as _accepted_trace_record
    from neuron_sim.solver.cg import cg_commit_force as _cg_commit_force
    from neuron_sim.solver.core.solver_common import kernel as _solver

    record = _accepted_trace_record.build(model)
    commit = _cg_commit_force.build(model)
    return (
        _solver.build(model), recorded_search(model),
        replace(record, input_names=('record_index', *record.input_names[1:]),
                output_names=('record_alpha', 'record_force', 'delta_cost')),
        replace(commit, input_names=('start_qacc', 'search', 'record_alpha', 'efc_force', 'record_force',
                                     'efc_active', 'efc_J'), output_names=('round_qacc', 'round_force')),
        replace(_solver.build(model, update_only=True), segment='zero_step_refresh'),
    )


def execute(model, data, direction, kernels):
    from neuron_sim.runtime import device as _device

    state = _device.upload(model, data)
    shapes = dict(search=(1,), Ma=(1,), Jaref=(4,), active=(4,), h=(1,), record_force=(4,),
                  round_qacc=(1,), round_force=(1,), alpha_records=(3,), cost_records=(3,),
                  delta_records=(3,), efc_force_records=(3, 4))
    batches = (data.nenv + 127) // 128
    for name in ('search', *(key for kernel in kernels for key in kernel.output_names)):
        if name not in state.fields:
            dtype = np.int32 if name in ('active', 'record_index') else np.float32
            state.fields[name] = shapes.get(name, ()), np.dtype(dtype)
            state.tensors[name] = [None] * batches
    state.fields['start_qacc'] = state.fields['qacc']
    state.tensors['start_qacc'] = state.tensors['qacc'].copy()
    padded = np.pad(direction, ((0, batches * 128 - data.nenv), (0, 0)))
    state.tensors['search'] = [_device._upload_batch(block, 'search', None) for block in padded.reshape(-1, 128, 1)]
    launches = []
    for kernel in kernels:
        _device._launch(model, state, kernel, launches)
    assert [(item['kernel'], item['nenv']) for item in launches] == [
        (kernel.segment, size) for kernel in kernels for size in (128, COUNT - 128)]
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in launches)
    names = (*kernels[1].output_names, *kernels[2].output_names, *kernels[3].output_names, *reference.FIELDS)
    assert set(names) <= state.written
    actual = {name: _device.read_field(state, name) for name in names}
    assert all(np.isfinite(value).all() for value in actual.values())
    assert np.isin(actual['active'], (0, 1)).all()
    actual['active'] = actual['active'].astype(bool)
    return actual, launches


def check_commit(actual, expected):
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


def check_numeric(actual, expected, name):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    scale = np.abs(expected.astype(float))
    bound = reference.EPS * (scale + 1)
    floor, tolerance = reference.TOLS.lookup(reference.KEY, name, 'chip')
    ratio = float(np.max(abs(actual.astype(float) - expected) / np.minimum(bound, tolerance * (scale + floor))))
    assert ratio <= 1, (name, ratio)
    return ratio


def verify(mjm, sources, model, data, direction, kinds, actual):
    entry = replace(init_context(model, data, data.qacc), search=direction)
    np.testing.assert_array_equal(direction, 1.)
    slope = (entry.Ma - data.qfrc_smooth - entry.qfrc_constraint)[:, 0]
    first = -slope / 2
    trial = reference.replay(model, data, entry, first)
    for point in (entry, trial):
        np.testing.assert_array_equal(point.active[:, 1:], False)
    right = (trial.Ma - data.qfrc_smooth - trial.qfrc_constraint)[:, 0]
    assert np.all((slope < 0) & (right > 0))
    newton = first - right / 2
    secant = first * np.clip(-slope / (right - slope), .1, .9)
    last = np.where((newton > 0) & (newton < first), newton, secant)
    steps = np.stack((np.zeros_like(first), first, last), axis=1)
    points = [entry, trial, reference.replay(model, data, entry, last)]
    costs = np.stack([point.cost for point in points], axis=1)
    forces = np.stack([point.efc_force for point in points], axis=1)
    delta = costs - costs[:, :1]
    index = np.argmin(delta, axis=1).astype(np.int32)
    np.testing.assert_array_equal(index, np.array([0, 2, 1])[kinds])
    for left, right in ((0, 1), (0, 2), (1, 2)):
        assert np.all(np.any(forces[:, left] != forces[:, right], axis=1))
    at = np.arange(data.nenv), index
    ratios = reference.check_line(mjm, sources, entry, actual)
    ratios['probe_step'] = check_numeric(actual['alpha_records'], steps, 'ls_step')
    ratios['probe_delta'] = check_numeric(-actual['delta_records'], -delta, 'ls_improvement')
    ratios['probe_cost'] = check_numeric(actual['cost_records'], costs, 'solver_cost')
    ratios['probe_force'] = check_numeric(actual['efc_force_records'], forces, 'efc_force')
    accepted = actual['alpha_records'][at]
    selected = reference.replay(model, data, entry, accepted)
    expected = dict(record_index=index, source_index=index.astype(np.float32), record_alpha=accepted,
                    record_force=actual['efc_force_records'][at], alpha=accepted,
                    delta_cost=actual['cost_records'][at] - actual['cost_records'][:, 0],
                    improvement=-actual['delta_records'][at],
                    round_qacc=selected.qacc, round_force=selected.qfrc_constraint,
                    qacc=selected.qacc, Ma=selected.Ma, Jaref=selected.Jaref)
    check_commit(actual, expected)
    np.testing.assert_array_equal(actual['neval'], 3)
    np.testing.assert_array_equal(actual['record_force'], actual['efc_force'])
    ratios['record_delta'] = check_numeric(-actual['delta_cost'], -delta[at], 'ls_improvement')
    ratios.update(reference.check_refresh(actual, selected))
    ratios['constraint'] = reference.check_mujoco(mjm, sources, actual)
    return expected, points, ratios


@pytest.fixture(scope='module')
def runs():
    mjm, sources, model, initial, direction = reference.inputs(3, ('reject', 'reject', 'earlier') * (COUNT // 3))
    for lane, source in enumerate(sources):
        if lane % 3 == 0:
            source.efc_D[1], source.efc_R[1] = 128, 1 / 128
            source.efc_frictionloss[1] = .875
            source.efc_aref[1] = .25 + 5 / 512
            source.qacc_smooth[:] = source.qfrc_smooth[:] = .125
        elif lane % 3 == 1:
            source.efc_aref[1] = .25 + 13 / 32
        offset = lane / 256
        source.efc_aref[0] -= offset
        source.qacc_smooth[:] += offset
        source.qfrc_smooth[:] += offset
    kernels = pipeline(model)
    original = np.arange(COUNT)
    results = []
    for order in (original, np.roll(original, 1), original):
        batch = [sources[lane] for lane in order]
        data = loader.put_data(mjm, batch, model, np.float32).replace(qacc=initial.qacc[order])
        np.testing.assert_array_equal(data.qacc_smooth, data.qfrc_smooth)
        np.testing.assert_array_equal(data.M, 1.)
        actual, launches = execute(model, data, direction[order], kernels)
        kinds = order % 3
        expected, points, ratios = verify(mjm, batch, model, data, direction[order], kinds, actual)
        witnesses = {}
        for kind, label in enumerate(KINDS):
            lane = int(np.flatnonzero(kinds == kind)[-1])
            witnesses[label] = dict(lane=lane, **{key: value[lane].tolist() for key, value in actual.items()})
        results.append((order, actual, expected, points))
    return results


@pytest.mark.parametrize('kind', range(3), ids=KINDS)
def test_mixed_commit(runs, kind):
    for order, actual, _, points in runs:
        lanes = np.flatnonzero(order % 3 == kind)
        assert np.any(lanes < 128) and np.any(lanes >= 128)
        changes = actual['delta_records'][lanes]
        chosen = np.argmin(changes, axis=1)
        np.testing.assert_array_equal(actual['record_index'][lanes], chosen)
        np.testing.assert_array_equal(actual['cost'][lanes], actual['cost_records'][lanes, chosen])
        np.testing.assert_array_equal(actual['round_force'][lanes], actual['qfrc_constraint'][lanes])
        if kind == 0:
            assert np.all(changes[:, 1:] > 0)
            np.testing.assert_array_equal(actual['record_alpha'][lanes], 0.)
            np.testing.assert_array_equal(actual['delta_cost'][lanes], 0.)
            for name in ('qacc', 'Ma', 'Jaref', *reference.FIELDS):
                np.testing.assert_array_equal(actual[name][lanes], getattr(points[0], name)[lanes], err_msg=name)
        else:
            assert np.all(actual['record_alpha'][lanes] > 0)
            assert np.all(actual['delta_cost'][lanes] < 0)
            assert np.all(changes[:, 2] < changes[:, 1]) if kind == 1 else np.all(changes[:, 2] > changes[:, 1])


@pytest.mark.parametrize('position', [1, 2], ids=['permuted', 'restored'])
def test_relaunch(runs, position):
    order, actual, _, _ = runs[position]
    for name, original in runs[0][1].items():
        assert actual[name].tobytes() == original[order].tobytes(), name


@pytest.mark.parametrize('kind,wrong_index', [(0, 2), (1, 0), (2, 2)], ids=KINDS)
@pytest.mark.parametrize('field', ['record_alpha', 'delta_cost', 'record_force', 'round_qacc', 'round_force'])
def test_wrong_point_rejected(runs, kind, wrong_index, field):
    order, actual, expected, points = runs[1]
    lane = np.flatnonzero(order % 3 == kind)[-1]
    wrong = points[wrong_index]
    replacement = dict(record_alpha=actual['alpha_records'][:, wrong_index], delta_cost=wrong.cost - points[0].cost,
                       record_force=wrong.efc_force, round_qacc=wrong.qacc, round_force=wrong.qfrc_constraint)
    corrupted = actual[field].copy()
    corrupted[lane] = replacement[field][lane]
    with pytest.raises(AssertionError, match=field):
        check_commit({**actual, field: corrupted}, expected)
