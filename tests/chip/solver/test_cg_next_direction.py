from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.chip_probe import Probe
from tests.solver.cg.test_cg_direction_update_replay import OUTPUTS, PORTS, freeze
from tests.solver.cg.test_cg_next_direction import _wrapper
from tests.support.cases.cg_direction_cases import DirectionInputs, direction_cases, reference_direction
from tests.support.mujoco_reference import metrics
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.segment_chip_measure import harness_path, metrics as cg_direction_rows_metrics

pytestmark = pytest.mark.chip

CASES = ('ordinary', 'same_grad', 'reverse', 'cross_dof', 'restart', 'bound', 'small_grad')
SIZES = (128, 129)
FAULTS = ('always_old', 'always_restart')


def mixture(size):
    with TemporaryDirectory() as folder:
        freeze(Path(folder), size)
        with np.load(Path(folder) / 'caller.npz') as packet:
            fields = DirectionInputs(*(packet[key].reshape(-1, 2)[:size] for key in DirectionInputs._fields))
    labels = np.arange(size) % 6
    labels[8] = 6
    for column, small in zip(fields, direction_cases(['small_grad'], np.float32), strict=True):
        column[8] = small[0]
    order = np.arange(size)
    order[[6, 4, 5, 3, -1]] = order[[4, 5, 6, -1, 3]]
    return fields, labels, order


@cache
def problem(case):
    masses = {'ordinary': (.5, 1), 'same_grad': (.5, 1), 'reverse': (.5, 1),
              'cross_dof': (.5, 1), 'small_grad': (1, 2**-23)}.get(case, (1, 1))
    bodies = ''.join(f'<body><joint type="slide"/><geom size=".1" mass="{mass}" contype="0" '
                     f'conaffinity="0"/></body>' for mass in masses)
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option solver="CG" gravity="0 0 0"/>'
                                           f'<worldbody>{bodies}</worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.nefc == 0 and not data.qfrc_smooth.any()
    return model, data, metrics.Tolerances.load()


def cg_direction_score(case, row, direction):
    """With diagonal mass and no forces, alpha=1 lands at qacc=Mgrad."""
    model, data, tols = problem(case)
    start = row.Mgrad - row.search
    results = metrics.check_cg_direction(model, data, start, row.search, row.gradold, row.Mgradold, 1.,
                                         'solve_cg@training', tols, 'kernel', search=direction,
                                         grad=row.grad, Mgrad=row.Mgrad)
    checks = {item.field: item for item in results}
    assert checks.keys() == {'cg:search', 'cg:grad', 'cg:Mgrad'}
    assert checks['cg:grad'].ok and checks['cg:Mgrad'].ok, [item.line() for item in results]
    return checks['cg:search']


def compile_probe(group, fault=None):
    from neuron_sim.solver.cg import cg_next_direction as _cg_next_direction
    from neuron_sim.runtime import conv as _conv

    emit = _cg_next_direction.emit

    def faulty(context, grad, gradold, Mgrad, Mgradold, search):
        beta, direction = emit(context, grad, gradold, Mgrad, Mgradold, search)
        if fault == 'always_old':
            square = context.binary('mul', beta, beta)
            restart = context.binary('lt', square, 1e-15)
            leak = context.binary('mul_rows', search, restart)
            context.issue('add', direction, direction, leak)
            for tile in (square, restart, leak):
                context.release(tile)
        else:
            context.issue('neg', direction, Mgrad)
        return beta, direction

    if fault:
        with patch.object(_cg_next_direction, 'emit', faulty):
            function, context = _wrapper(group, 2)
    else:
        function, context = _wrapper(group, 2)
    shapes = ((128, group, 2, 1),) * len(PORTS)
    kernel = _conv.Kernel('cg_next_direction', PORTS, OUTPUTS, group, dict(context.instructions, DMA=7),
                          context.peak, function, shapes)
    return Probe(kernel)


def launch_pair(size, fault=None):
    from neuron_sim.runtime import device as _device

    fields, labels, order = mixture(size)
    selected = np.flatnonzero(order != np.arange(size))
    group = (size + 127) // 128
    probe = compile_probe(group, fault)
    first, = probe.kernel.batches(SimpleNamespace(nenv=size, **fields._asdict()))
    probe.bind(*first)
    runs = []
    for indices in (np.arange(size), order):
        inputs = DirectionInputs(*(column[indices] for column in fields))
        if runs:
            partitions = np.unique(selected // group)
            for name, tile in zip(PORTS, first, strict=True):
                tile.reshape(-1, 2)[selected] = getattr(inputs, name)[selected]
                _device.write(probe.view._data, name, partitions, tile[partitions], probe.view._recorder)
        elapsed, = probe.launch()
        beta, direction = probe.read()
        assert beta.shape == (128, group, 1, 1) and direction.shape == (128, group, 2, 1)
        assert beta.dtype == direction.dtype == np.float32
        for name, actual in probe.view.read(*PORTS).items():
            np.testing.assert_array_equal(actual.reshape(-1, 2)[:size].view('u4'), getattr(inputs, name).view('u4'))
        runs.append((inputs, labels[indices], beta.ravel()[:size], direction.reshape(-1, 2)[:size], elapsed))
    return probe.stats, selected, runs


def validate(run):
    inputs, labels, beta, direction, elapsed = run
    dy, expected, search = reference_direction(inputs)
    np.testing.assert_array_equal(beta, expected, strict=True)
    recorded = {}
    for index, label in enumerate(labels):
        case = CASES[label]
        row = DirectionInputs(*(column[index] for column in inputs))
        result = cg_direction_score(case, row, direction[index])
        assert result.ok, (index, case, result.line())
        branch = 'restart' if dy[index] < mujoco.mjMINVAL else (
            'dynamic_bound' if case in ('bound', 'small_grad') else 'ordinary')
        record = dict(branch=branch, inputs={key: value.tolist() for key, value in row._asdict().items()},
                      dy=float(dy[index]), reference=[float(expected[index]), search[index].tolist()],
                      chip=[float(beta[index]), direction[index].tolist()],
                      check=dict(ok=result.ok, err=result.err, tol=result.tol))
        assert recorded.setdefault(case, record) == record
    np.testing.assert_array_equal(direction, search, strict=True)
    assert recorded.keys() == set(CASES)
    return dict(execute_us=elapsed, cases=recorded, lanes=labels.tolist())


def protect(selected, runs):
    before, after = runs
    for left, right in zip((*before[0], *before[2:4]), (*after[0], *after[2:4]), strict=True):
        np.testing.assert_array_equal(np.delete(left, selected, axis=0).view('u4'),
                                      np.delete(right, selected, axis=0).view('u4'))
    changed = np.flatnonzero(np.any(before[3] != after[3], axis=1))
    np.testing.assert_array_equal(changed, selected)
    assert np.all(np.sign(before[2][selected]) != np.sign(after[2][selected]))


def contrasts(runs):
    for inputs, labels, beta, direction, _ in runs:
        ordinary, same, reverse, cross, restart, bound, small = [np.flatnonzero(labels == label)[0]
                                                               for label in range(len(CASES))]
        np.testing.assert_array_equal(beta[[same, reverse, restart]], 0)
        assert beta[ordinary] > beta[cross] > 0 and beta[bound] < 0 and beta[small] < beta[bound]
        assert direction[ordinary, 0] > direction[cross, 0] > 0 > direction[ordinary, 1]
        assert direction[bound, 0] < 0 and direction[small, 1] < 0
        for column in inputs:
            diff = np.flatnonzero(column[ordinary] != column[cross])
            np.testing.assert_array_equal(diff, [1] if column is inputs.Mgradold else [])
        np.testing.assert_array_equal(direction + inputs.Mgrad, beta[:, None] * inputs.search)


def reject(size, fault):
    _, _, runs = launch_pair(size, fault)
    failures = []
    for inputs, labels, beta, direction, _ in runs:
        _, expected, correct = reference_direction(inputs)
        np.testing.assert_array_equal(beta, expected, strict=True)
        affected = expected == 0 if fault == 'always_old' else expected != 0
        np.testing.assert_array_equal(np.any(direction != correct, axis=1), affected)
        rejected = {}
        for case in (('restart', 'reverse') if fault == 'always_old' else ('ordinary', 'bound')):
            index = np.flatnonzero(labels == CASES.index(case))[0]
            row = DirectionInputs(*(column[index] for column in inputs))
            result = cg_direction_score(case, row, direction[index])
            assert not result.ok and result.err > result.tol, (fault, case, result.line())
            rejected[case] = dict(err=result.err, tol=result.tol, search=direction[index].tolist())
        failures.append(rejected)
    return failures


@pytest.fixture(scope='module', params=SIZES)
def cg_direction_batch(request):
    return launch_pair(request.param)


def test_mixed_directions(cg_direction_batch):
    for run in cg_direction_batch[2]:
        validate(run)


def test_partial_switch(cg_direction_batch):
    protect(*cg_direction_batch[1:])


def test_history_and_cross_dof(cg_direction_batch):
    contrasts(cg_direction_batch[2])


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('fault', FAULTS)
def test_detect_fault(size, fault):
    reject(size, fault)


def measure(size):
    stats, selected, runs = launch_pair(size)
    protect(selected, runs)
    contrasts(runs)
    return dict(nenv=size, G=(size + 127) // 128, selected=selected.tolist(), resources=stats,
                runs=[validate(run) for run in runs], rejected={fault: reject(size, fault) for fault in FAULTS})


ALPHA = .25
CG_DIRECTION_ROWS_SIZES = (1, 7, 129)


def build(model):
    from neuron_sim.solver.cg import cg_next_direction as _cg_next_direction, cg_precondition_gradient as _cg_precondition_gradient
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    cx = _conv.Context(1)
    cx.model = model
    fields = dict(M=cx.temp(model.nC, 1), gradold=cx.temp(model.nv, 1), grad=cx.temp(model.nv, 1),
                  efc_J=cx.temp(5, model.nv))
    factors, inverse = cx.temp(model.nC, 1), cx.temp(model.nv, 1)
    factor_m.emit_factor(cx, model, fields['M'], factors, inverse)
    old = _cg_precondition_gradient.emit(cx, factors, inverse, fields['gradold'])
    pre = _cg_precondition_gradient.emit(cx, factors, inverse, fields['grad'])
    previous = cx.binary('neg', old)
    beta, direction = _cg_next_direction.emit(cx, fields['grad'], fields['gradold'], pre, old, previous)
    rate = _matvec.emit_jv(cx, fields['efc_J'], direction)
    raw = cx.binary('mul_rows', previous, beta)
    cx.issue('sub', raw, raw, fields['grad'])
    outputs = dict(Mgradold=old, Mgrad=pre, beta=beta, search=direction, Jv=rate,
                   stale_Jv=_matvec.emit_jv(cx, fields['efc_J'], previous),
                   raw_Jv=_matvec.emit_jv(cx, fields['efc_J'], raw))
    return solve_cg._leaf('cg_direction_rows', cx, fields, outputs)


@cache
def point(index):
    """In logical column order M^-1 H = diag(2,5,8), with weights 4:4:1."""
    cols = np.roll(np.arange(3), index % 3)
    masses = np.empty(3)
    masses[cols] = [8, 8, 2]
    bodies = ''.join(f'<body><joint name="j{col}" type="slide"/>'
                     f'<geom size=".1" mass="{mass}" contype="0" conaffinity="0"/></body>'
                     for col, mass in enumerate(masses))
    rows = ''.join(f'<joint joint1="j{col}" solimp="{imp} {imp} .01"/>'
                   for col, imp in zip(cols, (1/3, 7/9, 7/8), strict=True))
    rows += ''.join(f'<joint joint1="j{cols[0]}" joint2="j{cols[1]}" polycoef="0 {sign} 0 0 0" '
                    f'solimp="{1/3} {1/3} .01"/>' for sign in (-1, 1))
    model = mujoco.MjModel.from_xml_string(f'<mujoco><option solver="CG" gravity="0 0 0" jacobian="dense"/>'
                                           f'<worldbody>{bodies}</worldbody><equality>{rows}</equality></mujoco>')
    data = mujoco.MjData(model)
    restart = index >= 6
    scale = 2.**-30 if restart else (1. if index < 3 else -2.)
    data.qfrc_applied[cols] = scale * np.array([8, -8, 2])
    mujoco.mj_forward(model, data)
    assert model.nC == model.nv == 3 and data.nefc == 5 and not data.efc_aref.any()
    jac = data.efc_J.reshape(5, 3)

    def gradient(qacc):
        product = np.empty(3)
        mujoco.mj_mulM(model, data, product, qacc)
        mujoco.mj_constraintUpdate(model, data, jac @ qacc - data.efc_aref, None)
        grad = product - data.qfrc_smooth - data.qfrc_constraint
        pre = np.empty((1, 3))
        mujoco.mj_solveM(model, data, pre, grad[None])
        return grad.astype('f'), pre[0].astype('f')

    gradold, old = gradient(np.zeros(3))
    grad, pre = gradient(-ALPHA * old.astype(float))
    dy = float(-old @ (grad - gradold))
    assert (0 < dy < mujoco.mjMINVAL) == restart and dy > 0
    beta = 0. if restart else .25
    search = -pre - beta * old
    assert np.count_nonzero(search) == (3 if restart else 2)
    if not restart:
        assert pre[cols[1]] != 0 and search[cols[1]] == 0
    inputs = dict(M=data.M.copy(), gradold=gradold, grad=grad, efc_J=jac.copy())
    reference = dict(Mgradold=old, Mgrad=pre, beta=[beta], search=search, Jv=jac @ search,
                     stale_Jv=jac @ -old, raw_Jv=jac @ (-grad - beta * old))
    return SimpleNamespace(model=model, data=data, inputs=inputs, reference=reference, dy=dy, cols=cols)


def batch(kernel, labels):
    values = {name: np.stack([point(int(label)).inputs[name] for label in labels]) for name in kernel.reads}
    batches = kernel.batches(SimpleNamespace(nenv=len(labels), **values))
    return tuple(np.concatenate(chunks) for chunks in zip(*batches, strict=True))


def score(case, actual, rate, table):
    checks = cg_direction_rows_metrics.check_cg_direction(
        case.model, case.data, np.zeros(3), -actual['Mgradold'], case.inputs['gradold'],
        actual['Mgradold'], ALPHA, 'solve_cg@training', table, 'kernel', search=actual['search'],
        grad=case.inputs['grad'], Mgrad=actual['Mgrad'], Jv=actual[rate])
    assert {check.field for check in checks} == {'cg:grad', 'cg:Mgrad', 'cg:search', 'cg:Jv'}
    return {check.field: check for check in checks}


def cg_direction_rows_validate(kernel, outputs, labels):
    values = dict(zip(kernel.writes, outputs, strict=True))
    for array in values.values():
        assert array.dtype == np.float32 and np.isfinite(array).all()
        assert array.shape[0] == (len(labels) + 127) // 128 * 128
    records = {}
    with harness_path():
        table = cg_direction_rows_metrics.Tolerances.load()
        for label in np.unique(labels):
            case = point(int(label))
            lanes = np.flatnonzero(labels == label)
            actual = {name: array[lanes[0], 0, :, 0] for name, array in values.items()}
            for name, array in values.items():
                np.testing.assert_array_equal(array[lanes, 0, :, 0], np.tile(actual[name], (len(lanes), 1)))
            checks = score(case, actual, 'Jv', table)
            first, = cg_direction_rows_metrics.check_cg_direction(case.model, case.data, np.zeros(3), None, None,
                                                                  None, 0., 'solve_cg@training', table, 'kernel',
                                                                  Mgrad=actual['Mgradold'])
            checks['old:Mgrad'] = first
            assert all(item.ok for item in checks.values()), [item.line() for item in checks.values()]
            jac = case.inputs['efc_J']
            np.testing.assert_array_equal(actual['Jv'], (jac @ actual['search']).astype('f'))
            np.testing.assert_array_equal(actual['stale_Jv'], (jac @ -actual['Mgradold']).astype('f'))
            raw = -case.inputs['grad'] - actual['beta'] * actual['Mgradold']
            np.testing.assert_array_equal(actual['raw_Jv'], (jac @ raw).astype('f'))
            rejected = {}
            if case.dy >= mujoco.mjMINVAL:
                assert abs(actual['beta'][0] - .25) <= 16 * np.finfo('f').eps * 1.25
                assert actual['Mgrad'][case.cols[1]] != 0
                assert np.all(actual['search'][case.cols[[0, 2]]] != 0)
                assert not np.array_equal(actual['stale_Jv'], actual['raw_Jv'])
                for fault in ('stale_Jv', 'raw_Jv'):
                    wrong = score(case, actual, fault, table)
                    assert {name for name, item in wrong.items() if not item.ok} == {'cg:Jv'}
                    rejected[fault] = wrong['cg:Jv'].err / wrong['cg:Jv'].tol
            else:
                assert actual['beta'][0] == 0 and np.all(actual['Jv'] != 0)
                np.testing.assert_array_equal(actual['search'], -actual['Mgrad'])
            records[str(label)] = dict(columns=case.cols.tolist(), dy=case.dy,
                                       inputs={key: val.tolist() for key, val in case.inputs.items()},
                                       reference={key: np.asarray(val).tolist() for key, val in case.reference.items()},
                                       chip={key: val.tolist() for key, val in actual.items()},
                                       error_over_tol={key: val.err / val.tol for key, val in checks.items()},
                                       rejected_over_tol=rejected)
    return records


def cg_direction_rows_measure():
    kernel = build(loader.put_model(point(0).model))
    probe = Probe(kernel)
    runs, points = [], {}
    for size in CG_DIRECTION_ROWS_SIZES:
        labels = np.arange(size) % 9
        orders = [np.arange(size)]
        if size > 1:
            orders.append(np.roll(orders[0], 3))
            assert labels[orders[1][-1]] != labels[-1]
        for order in orders:
            probe.bind(*batch(kernel, labels[order]))
            times = probe.launch()
            assert len(times) == (size + 127) // 128 and all(np.isfinite(times)) and min(times) > 0
            outputs = probe.read()
            for key, record in cg_direction_rows_validate(kernel, outputs, labels[order]).items():
                assert points.setdefault(key, record) == record
            runs.append(dict(nenv=size, labels=labels[order].tolist(), execute_us=times))
    return dict(device='trn2', dtype='float32', alpha=ALPHA, resources=probe.stats, points=points, runs=runs)


@pytest.fixture(scope='module')
def measured():
    return cg_direction_rows_measure()


@pytest.mark.parametrize('index', range(9))
def test_direction_rows(measured, index):
    record = measured['points'][str(index)]
    assert record['reference']['beta'] == ([0.] if index >= 6 else [.25])
    if index < 6:
        assert record['reference']['Jv'][1] == 0
        assert min(record['rejected_over_tol'].values()) > 1
    else:
        assert record['chip']['beta'] == [0.]


@pytest.mark.simulator
@pytest.mark.compiled
def test_simulation_levels(tmp_path):
    from tests.support import kernel_contract_checks as _testing

    kernel = build(loader.put_model(point(0).model))
    labels = np.arange(9)
    args = batch(kernel, labels)
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    compiled, _, counts = compile_program(kernel, args, tmp_path)
    for _level, outputs in [('nki', simulated), ('compiled', compiled)]:
        cg_direction_rows_validate(kernel, outputs, labels)
