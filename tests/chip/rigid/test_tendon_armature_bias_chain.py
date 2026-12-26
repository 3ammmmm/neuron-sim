from functools import cache

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.rigid.tendons.test_tendon_inertia_chain import _model
from tests.support.segment_chip_measure import kernel_compare, metrics, mjref, runner, segments

pytestmark = pytest.mark.chip

MODES = {'off': (0, 0), 'fixed': (2, 0), 'spatial': (0, 1.5), 'both': (2, 1.5)}


def __getattr__(name):
    if name == 'STAGES':
        from neuron_sim.rigid.core.crb import kernel as crb
        from neuron_sim.rigid.tendons.tendon import kernel as tendon
        from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

        return (tendon, crb, tendon_bias)
    raise AttributeError(name)


def _frames(mjm, size):
    states = []
    rigid = np.empty((size, mjm.nv), np.float32)
    for index in range(size):
        state = mujoco.MjData(mjm)
        state.qpos[:] = ((.125, -.25), (-.5, .375))[index % 2]
        state.qpos[0] += (index // 8) / 128
        state.qvel[:] = ((1, -.75), (0, 0), (-1, .75), (2, -1.5))[index // 2 % 4]
        mujoco.mj_forward(mjm, state)
        force = np.empty(mjm.nv)
        mujoco.mj_rne(mjm, state, 0, force)
        rigid[index] = force
        states.append(state)
    return states, rigid


def _chip(model, initial, stages, stats):
    from tests.support import kernel_contract_checks as _testing

    view = _testing.resident_view(model, initial)
    fields = []
    for stage in stages:
        name = stage.BINDING.segment
        state = launcher.run_segment(model, view._data, name, device='trn')
        record = launcher.last_run()
        assert state is view._data and record['executed'] == 'chip'
        launches = record['launches']
        assert [event['nenv'] for event in launches] == [min(128, initial.nenv - start)
                                                        for start in range(0, initial.nenv, 128)]
        assert all(event['executed'] == 'chip' and event['kernel'] == name for event in launches)
        stats[name] = [event['seconds'] for event in launches]
        fields.extend(stage.BINDING.writes)
    outputs = view.read(*fields)
    for field, value in outputs.items():
        assert np.isfinite(value).all(), field
        if value.dtype.kind == 'f':
            assert value.dtype == np.float32, field
    return loader.get_data(model, initial.replace(**outputs))


def _compare(mjm, states, actual, numpy_ref):
    STAGES = __getattr__('STAGES')
    tolerances = metrics.Tolerances.load()
    assert tolerances.has_chip()
    table = metrics.CaseTolerances(tolerances, {})
    ratios = {}
    for stage in STAGES:
        name = stage.BINDING.segment
        segment = segments.get(name)
        expected = [runner.snapshot(segment, mjm, state, None) for state in states]
        case = runner.Case(segment, name, '*', '', None, len(states), 0, 0, 1, mjm, mjm, states, expected, {})
        checks = runner.compare(case, actual, table, 'float32', np.float32)
        assert {check.field for check in checks} == set(segment.writes)
        checks += kernel_compare.kernel_vs_reference(case, actual, numpy_ref, table, 'chip')
        for check in checks:
            assert check.ok, check.line()
            if check.tol:
                ratios[check.field] = float(check.err / check.tol)
    return ratios


def _ratio(delta, total, base):
    bound = 16 * np.finfo(np.float32).eps * (1 + abs(total) + abs(base))
    return float(np.max(abs(delta - (total - base)) / bound))


def _reject(field, wrong, numpy_ref, baseline, expected, unarmed):
    segment = 'crb' if field == 'M' else 'tendon_bias'
    floor, limit = metrics.Tolerances.load().for_model('*').lookup(segment, field, 'chip')
    check = metrics.check_array(field, wrong, numpy_ref[field].astype(np.float64), floor, limit, np.float32)
    ratio = _ratio(wrong.astype(np.float64) - baseline[field], expected[field], unarmed[field])
    assert not check.ok and check.err > limit and ratio > 1, check.line()
    return {'chip_error_over_limit': float(check.err / limit), 'delta_error_over_bound': ratio}


@cache
def _run(size, mode):
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    STAGES = __getattr__('STAGES')
    mjm = _model(*MODES[mode])
    model = loader.put_model(mjm).cast(np.float32)
    states, rigid = _frames(mjm, size)
    entry = loader.put_data(mjm, states, model, np.float32)
    inputs = set().union(*(stage.BINDING.reads for stage in STAGES)) - {'ten_J', 'qfrc_bias'}
    initial = loader.make_data(model, size, np.float32).replace(
        qfrc_bias=rigid, **{field: getattr(entry, field) for field in inputs})
    stats = {'launch_seconds': {}, 'armature': MODES[mode], 'nenv': size}
    actual = _chip(model, initial, STAGES, stats['launch_seconds'])
    reference = initial
    for stage in STAGES:
        reference = launcher.run_segment(model, reference, stage.BINDING.segment, device='reference')
    numpy_ref = loader.get_data(model, reference)
    stats['error_over_limit'] = _compare(mjm, states, actual, numpy_ref)
    expected = {'M': np.stack([mjref.dense(mjm, state, 'M') for state in states]),
                'qfrc_bias': np.stack([state.qfrc_bias for state in states])}
    if mode == 'off':
        baseline, unarmed = actual, expected
        assert np.all(rigid != 0) and np.all(actual['M'][:, 1, 0] != 0)
    else:
        baseline, unarmed, _ = _run(size, 'off')
    delta = {field: actual[field].astype(np.float64) - baseline[field] for field in expected}
    ratios = {field: _ratio(delta[field], expected[field], unarmed[field]) for field in expected}
    jac = actual['ten_J'].astype(np.float64)
    outer = np.einsum('eti,t,etj->eij', jac, mjm.tendon_armature, jac)
    ratios['outer'] = _ratio(outer, expected['M'], unarmed['M'])
    assert all(value <= 1 for value in ratios.values()), ratios
    stats['delta_error_over_bound'] = ratios
    stats['peak_abs_delta'] = {field: float(abs(value).max()) for field, value in delta.items()}
    stats['first_seven'] = {'spatial_J': jac[:7, 1].tolist(), 'delta_M10': delta['M'][:7, 1, 0].tolist(),
                            'delta_bias': delta['qfrc_bias'][:7].tolist()}
    np.testing.assert_array_equal(jac[:2], jac[2:4])
    np.testing.assert_array_equal(jac[:2], jac[4:6])
    np.testing.assert_array_equal(actual['M'][:2], actual['M'][2:4])
    np.testing.assert_array_equal(actual['M'][:2], actual['M'][4:6])
    np.testing.assert_array_equal(delta['qfrc_bias'][2:4], 0)
    np.testing.assert_array_equal(delta['qfrc_bias'][:2], delta['qfrc_bias'][4:6])
    assert np.all(jac[:2] != 0) and not np.array_equal(jac[0, 1], jac[1, 1])
    if size > 128:
        assert not np.array_equal(jac[0, 1], jac[128, 1])
    if mode != 'off':
        assert np.all(delta['M'][:2, 1, 0] != 0)
        duplicate = actual['M'] + delta['M'].astype(np.float32)
        stats['double_mass'] = _reject('M', duplicate, numpy_ref, baseline, expected, unarmed)
    if mjm.tendon_armature[1]:
        assert np.all(delta['qfrc_bias'][:2] != 0)
        for field in delta:
            assert not np.array_equal(delta[field][0], delta[field][1])
        stats['stale_launch_seconds'] = {}
        previous = np.roll(actual['ten_J'], 1, axis=0)
        previous[0] = actual['ten_J'][1]
        assert np.all(np.any(previous[:, 1] != jac[:, 1], axis=1))
        stale = initial.replace(ten_J=previous)
        wrong = _chip(model, stale, (crb, tendon_bias), stats['stale_launch_seconds'])
        stats['stale'] = {field: _reject(field, wrong[field], numpy_ref, baseline, expected, unarmed)
                          for field in expected}
    else:
        np.testing.assert_array_equal(actual['qfrc_bias'], rigid)
    return actual, expected, stats


@pytest.mark.parametrize('size', [7, 129])
@pytest.mark.parametrize('mode', MODES)
def test_tendon_armature_bias_chain(size, mode):
    _run(size, mode)
