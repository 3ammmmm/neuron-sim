"""One active boxstack step, with no derived C fields in the reference input."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from tests.support.cases.cases import CASES, rebuild

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments

RECIPE, = (case for case in CASES if case.xml == 'boxstack/boxstack.xml' and case.solver == mujoco.mjtSolver.mjSOL_CG)
CG = segments.get('solve_cg')
TABLE = metrics.Tolerances.load().for_model('boxstack')


@pytest.fixture(scope='module', params=['training', 'validation'])
def mode(request):
    return request.param


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def before(request, mode):
    original, initial = rebuild(RECIPE)
    mjm = mjref.with_options(original, CG.variants[mode])
    start = runner.state_only(mjm, initial)
    reference, = testing.staged(mjm, [start], 'mj_fwdPosition', 'mj_fwdVelocity',
                                'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(request.param)
    data = loader.put_data(mjm, [start], model, request.param)
    assert not data.efc_active.any() and not data.qfrc_constraint.any()
    for segment in ('kinematics', 'com_pos', 'camlight', 'crb', 'factor_m', 'contact_assemble', 'constraint_assemble',
                    'com_vel', 'passive', 'rne', 'acceleration'):
        data = run_segment(model, data, segment, device='reference')
    return model, mjm, start, data, reference


def _check_rows(model, mjm, data, reference, segment, mode=None):
    contacts = [mjref.contacts(mjm, reference)]
    got = loader.get_data(model, data)
    level = data.dtype.name
    matched = metrics.match_contacts(mjm, contacts, got, 'contact_assemble', TABLE, level, level)
    key = segments.tolerance_key(segment, mode)
    rows = metrics.match_rows(mjm, [mjref.efc(mjm, reference, carried=True)], contacts, got, matched,
                              key, TABLE, level, level, fields=segment.row_fields)
    for check in [*matched.results, *rows]:
        assert check.ok, check.line()


def _field(data, reference, segment, name):
    floor, tolerance = TABLE.lookup(segment, name, data.dtype.name)
    return metrics.check_array(name, getattr(data, name), np.stack([getattr(reference, name)]),
                               floor, tolerance, data.dtype)


def _check_fields(data, reference, segment, fields):
    for name in fields:
        check = _field(data, reference, segment, name)
        assert check.ok, check.line()


def test_pre_solve_active_rows(before):
    model, mjm, _, assembled, reference = before
    assert not reference.warning.number.any() and (reference.contact.efc_address >= 0).any()
    assert np.count_nonzero(assembled.efc_active) == reference.nefc > 0
    _check_rows(model, mjm, assembled, reference, segments.get('constraint_assemble'))
    _check_fields(assembled, reference, 'acceleration', ('qacc_smooth', 'qfrc_smooth'))


@pytest.fixture(scope='module')
def solved(before):
    model, mjm, _, assembled, reference = before
    after, = testing.staged(mjm, [reference], 'mj_fwdConstraint')
    return run_segment(model, assembled, 'solve_cg', device='reference'), after


def test_post_solve_response(before, solved, mode):
    model, mjm, _, _, _ = before
    data, reference = solved
    assert not reference.warning.number.any() and np.any(reference.qfrc_constraint)
    assert np.any(data.qfrc_constraint) and np.any(data.qacc != data.qacc_smooth)
    _check_fields(data, reference, segments.tolerance_key(CG, mode), CG.writes)
    _check_rows(model, mjm, data, reference, CG, mode)


@pytest.fixture(scope='module')
def final(before, solved):
    model, mjm, start, _, _ = before
    reference, = testing.staged(mjm, [start], 'mj_step')
    assert not reference.warning.number.any() and reference.time == start.time + mjm.opt.timestep
    return run_segment(model, solved[0], 'integrate_euler', device='reference'), reference


def test_final_position_velocity(final):
    data, reference = final
    _check_fields(data, reference, 'step', ('qpos', 'qvel', 'act', 'time'))


def test_skip_constraint_response(before, solved, final):
    model, _, _, _, _ = before
    data, _ = solved
    result, reference = final
    _check_fields(result, reference, 'step', ('qvel',))
    without = data.replace(qacc=data.qacc_smooth, qfrc_constraint=np.zeros_like(data.qfrc_constraint))
    wrong = run_segment(model, without, 'integrate_euler', device='reference')
    check = _field(wrong, reference, 'step', 'qvel')
    assert not check.ok and np.isfinite(check.err) and check.err > check.tol, check.line()
