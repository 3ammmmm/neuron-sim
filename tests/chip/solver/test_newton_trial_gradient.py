"""Replay equality targets in place on trn2, without advancing the Newton point."""

import os
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.accounting import Recorder
from tests.chip.solver.test_newton_mass_base import build
from tests.chip.solver.test_newton_mass_base import _launch
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

AXES = ((), (0,), (1,), (2,), (0, 1), (1, 2), (0, 2))
FAULTS = ('missing_column', 'gradient_only')
POINTS = np.array([[.25, -.5, .75], [-.75, .125, .5]])
EPS = 16 * float(np.finfo(np.float32).eps)
XML = """<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <default><joint type="slide" axis="1 0 0" armature="2"/>
    <geom mass="1" size=".1" contype="0" conaffinity="0"/></default>
  <worldbody><body><joint name="a"/><geom/>
    <body><joint name="b"/><geom/><body><joint name="c"/><geom/></body></body>
  </body></worldbody>
  <equality>
    <joint joint1="a" joint2="b" polycoef="0 .75 0 0 0" solimp=".4 .4 .001"/>
    <joint joint1="b" joint2="c" polycoef="0 -1.25 0 0 0" solimp=".6 .6 .001"/>
  </equality>
</mujoco>"""


def _inputs(model, state, point):
    jac = state.efc_J.reshape(2, 3)
    mujoco.mj_constraintUpdate(model, state, jac @ point - state.efc_aref, None)
    assert np.all(jac[:, 1] != 0) and np.all(state.efc_force != 0)
    signs = np.ones((len(AXES) + len(FAULTS), 3), np.float32)
    for index, axes in enumerate((*AXES, (0, 1), (0, 1))):
        signs[index, list(axes)] = -1
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    mass = state.M * signs[:, rows] * signs[:, model.M_colind]
    signed_jac = jac * signs[:, None, :]
    curvature_jac = signed_jac.copy()
    curvature_jac[-2, :, 1] = jac[:, 1]
    curvature_jac[-1] = jac
    curvature_mass = mass.copy()
    curvature_mass[-1] = state.M
    shape = (len(signs), 2)
    curvature = SimpleNamespace(nenv=len(signs), M=curvature_mass, efc_J=curvature_jac,
                                efc_D=np.broadcast_to(state.efc_D, shape), efc_active=np.ones(shape, bool))
    gradient = SimpleNamespace(nenv=len(signs), M=mass, qacc=point * signs, qfrc_smooth=state.qfrc_smooth * signs,
                               efc_J=signed_jac, efc_force=np.broadcast_to(state.efc_force, shape))
    return signs, curvature, gradient


def _execute(model, curvature, gradient):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    packed = _device.DeviceData(curvature.nenv, np.float32, {}, {}, {})
    launches = []

    def launch(kernel, inputs, shape):
        if inputs is not None:
            batch, = kernel.batches(inputs)
            for name, array in zip(kernel.reads, batch, strict=True):
                packed.tensors[name] = [_device._upload_batch(array, name, None)]
        for name in kernel.writes:
            packed.fields[name] = ((1, *shape), np.dtype(np.float32))
            packed.tensors[name] = [None]
        _device._launch(model, packed, kernel, launches)

    launch(build(model, 'axis_sign_curvature'), curvature, (3, 3))
    launch(_newton_trial_gradient.build(model), gradient, (3, 1))
    packed.tensors['h'] = packed.tensors['curvature']
    launch(_newton_direction.build(model), None, (3,))
    assert [entry['executed'] for entry in launches] == ['chip'] * 3
    assert all(entry['nenv'] == curvature.nenv for entry in launches)
    base, hessian, grad, search = (_device.read_field(packed, name)[:, 0]
                                   for name in ('base', 'curvature', 'grad', 'direction'))
    for array in (base, hessian, grad, search):
        assert array.dtype == np.float32 and np.isfinite(array).all()
    return base, hessian, grad[..., 0], search, launches


def _experiment():
    from tests.support.mujoco_reference import metrics

    model = mujoco.MjModel.from_xml_string(XML)
    state = mujoco.MjData(model)
    state.qfrc_applied[:] = [4, -3, 2]
    mujoco.mj_forward(model, state)
    converted = loader.put_model(model)
    mass = np.empty((3, 3))
    mujoco.mj_fullM(model, state, mass)
    assert np.all(mass[np.triu_indices(3, 1)] != 0)
    jac = state.efc_J.reshape(2, 3)
    terms = state.efc_D[:, None, None] * jac[:, :, None] * jac[:, None, :]
    reference = mass + terms.sum(axis=0)
    assert np.linalg.eigvalsh(reference).min() > 0
    bound = EPS * (abs(mass) + abs(terms).sum(axis=0) + 1)
    results = []
    table = metrics.Tolerances.load()
    for point in POINTS:
        signs, curvature, gradient = _inputs(model, state, point)
        base, hessian, grad, search, launches = _execute(converted, curvature, gradient)
        rows = []
        for index, sign in enumerate(signs):
            transform = np.outer(sign, sign)
            error = abs(hessian[index] * transform - reference)
            direction = search[index] * sign
            force = grad[index] * sign
            fields = metrics.check_newton_direction(model, state, point, 'solve_newton@training', table,
                                                    'kernel', search=direction, grad=force)
            rows.append(dict(sign=sign, mass=base[index] * transform, h=hessian[index],
                             curvature_error=error.max(), curvature_ratio=(error / bound).max(),
                             search=direction, grad=force, fields={field.field: field for field in fields}))
        results.append((rows, launches, mass, reference))
    return results


def _check(run, index):
    rows, _, mass, reference = run
    row = rows[index]
    grad, search = row['grad'], row['search']
    gradient, direction = row['fields']['newton:grad'], row['fields']['newton:search']
    assert gradient.ok, gradient.line()
    if index >= len(AXES):
        assert row['curvature_ratio'] > 1 and not direction.ok, direction.line()
        np.testing.assert_array_equal(grad, rows[AXES.index((0, 1))]['grad'])
        return
    np.testing.assert_array_equal(row['mass'], mass)
    assert row['curvature_ratio'] <= 1, row
    assert direction.ok, direction.line()
    assert grad @ search < 0
    if index:
        changed = np.outer(row['sign'], row['sign']) < 0
        assert np.any((rows[0]['h'] * row['h'] < 0) & changed)
    expected = np.linalg.solve(reference, -grad.astype(float))
    condition = np.linalg.cond(reference, np.inf)
    forward = abs(search - expected) / (EPS * condition * (abs(expected) + 1))
    products = reference * search
    residual = abs(products.sum(axis=1) + grad) / (EPS * (abs(products).sum(axis=1) + abs(grad) + 1))
    assert forward.max() <= 1 and residual.max() <= 1
    return dict(cond_inf=condition, forward_ratio=forward.max(), residual_ratio=residual.max(),
                dot=float(grad @ search))


@pytest.fixture(scope='module')
def runs():
    return _experiment()


@pytest.mark.parametrize('point', range(len(POINTS)))
@pytest.mark.parametrize('case', (*AXES, *FAULTS), ids=[str(case) for case in (*AXES, *FAULTS)])
def test_axis_sign(runs, point, case):
    _check(runs[point], (*AXES, *FAULTS).index(case))


def _report():
    points = []
    for point, run in zip(POINTS, _experiment(), strict=True):
        rows, launches, mass, reference = run
        cases = []
        for index, row in enumerate(rows):
            checks = _check(run, index)
            fields = {name: dict(error=value.err, tolerance=value.tol, ok=value.ok)
                      for name, value in row['fields'].items()}
            cases.append(dict(case=(*AXES, *FAULTS)[index], h=row['h'].tolist(), recovered_grad=row['grad'].tolist(),
                              recovered_search=row['search'].tolist(), curvature_error=row['curvature_error'],
                              curvature_ratio=row['curvature_ratio'], metrics=fields, solve=checks))
        points.append(dict(qacc=point.tolist(), launches=launches, cases=cases))
    return dict(target='trn2', visible_cores=os.environ.get('NEURON_RT_VISIBLE_CORES'), mass=mass.tolist(),
                reference=reference.tolist(), points=points)


KEY = 'solve_newton@training'
BOUND = 16 * float(np.finfo(np.float32).eps)
NEWTON_TARGET_SHIFT_XML = '''<mujoco>
  <option gravity="0 0 0" solver="Newton" jacobian="dense"><flag island="disable"/></option>
  <worldbody><body>
    <joint name="x" type="slide" axis="1 0 0"/>
    <joint name="y" type="slide" axis=".5 .8660254037844386 0"/>
    <geom mass="2" size=".1" contype="0" conaffinity="0"/>
  </body></worldbody>
  <equality>
    <joint joint1="x" joint2="y" polycoef="0 1 0 0 0" solimp=".5 .5 .001"/>
    <joint joint1="y" solimp=".75 .75 .001"/>
  </equality>
</mujoco>'''
CASES = {
    'shared': ((0, 0), (1, 0)),
    'single': ((1, -1), (0, .5)),
    'both': ((-.5, .25), (.5, 1)),
    'opposed': ((.75, 1), (2, -.25)),
    'cancel': ((-1, -1), (1.5, .25)),
    'small': ((.125, -.25), (.03125, .0625)),
}
STAGES = dict(base=0, positive=1, negative=-1, restored=0)


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch import linesearch_row_rate as _linesearch_row_rate
    from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    cx = _conv.Context(1)
    sizes = dict(M=(model.nC, 1), efc_J=(2, model.nv), efc_D=(2, 1), efc_active=(2, 1), efc_aref=(2, 1),
                 qacc=(model.nv, 1), qfrc_smooth=(model.nv, 1), qacc_smooth=(model.nv, 1))
    fields = {name: cx.temp(*size, nl.int32 if name == 'efc_active' else nl.float32) for name, size in sizes.items()}
    state = _solver.emit_init_context(cx, model, fields)
    outputs = {name: state[name] for name in ('Jaref', 'active', 'efc_force')}
    ma, constraint, grad = _newton_trial_gradient.emit(cx, model, fields['M'], fields['qacc'], fields['qfrc_smooth'],
                                                      fields['efc_J'], state['efc_force'])
    hessian = _solve_newton_iter.emit_hessian(cx, model, fields | state)
    search = _newton_direction.emit(cx, cx.binary('copy', hessian), cx.binary('copy', grad))
    rate = _linesearch_row_rate.emit(cx, fields['efc_J'], fields['efc_active'], search)
    outputs.update(Ma=ma, qfrc_constraint=constraint, grad=grad, H=hessian, search=search, Jv=rate)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def project(mass, jac, weights, enabled, target, point, force, smooth):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate((mass, jac, weights, enabled, target, point, force, smooth)):
            nisa.dma_copy(dst=slots[index], src=source)
        _solve_newton_iter.execute_ops(slots, ops)
        results = []
        for index in indices:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return _conv.Kernel('target_shift', tuple(fields), tuple(outputs), 1, cx.instructions, cx.slot_bytes, project,
                        shapes[:len(fields)], tuple(np.int32 if key == 'efc_active' else np.float32 for key in fields))


def _sequence(probe, data, shifts):
    from neuron_sim.runtime import device as _device

    kernel = probe.kernel
    packed = _device.DeviceData(data.nenv, np.float32, {}, {}, {})
    batches = list(kernel.batches(data))
    for index, name in enumerate(kernel.reads):
        packed.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    packed.fields['efc_aref'] = ((2,), np.dtype(np.float32))
    for name, shape in zip(kernel.writes, probe.shapes, strict=True):
        tail = shape[2:] if shape[-1] != 1 else shape[2:3]
        packed.fields[name] = (tail, np.dtype(np.int32 if name == 'active' else np.float32))
        packed.tensors[name] = [None] * len(batches)
    history, events = {}, {}
    for stage, sign in STAGES.items():
        target = data.efc_aref + sign * shifts
        if stage != 'base':
            _device.write(packed, 'efc_aref', np.arange(data.nenv), target, Recorder())
        launches = events[stage] = []
        _device._launch(probe, packed, kernel, launches)
        for event in launches:
            event['sbuf_peak'] = probe.stats['sbuf_bytes_per_partition']
        assert [event['nenv'] for event in launches] == [min(128, data.nenv - start)
                                                        for start in range(0, data.nenv, 128)]
        assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
        result = history[stage] = {name: _device.read_field(packed, name) for name in kernel.writes}
        assert all(np.isfinite(value).all() for value in result.values())
        if stage != 'base':
            for name in result if stage == 'restored' else ('H', 'Ma', 'active'):
                np.testing.assert_array_equal(result[name], history['base'][name], err_msg=name)
    return history, events


def _newton_target_shift_check(raw, source, mass, point, target, got, previous, tols):
    source.efc_aref[:] = target
    jac = source.efc_J.reshape(2, 2)
    residual = jac @ point - target
    mujoco.mj_constraintUpdate(raw, source, residual, None)
    np.testing.assert_array_equal(source.efc_state, mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
    np.testing.assert_array_equal(got['active'], 1)
    hessian = mass + jac.T @ np.diag(source.efc_D) @ jac
    np.testing.assert_array_equal(got['H'], np.tril(hessian).astype(np.float32))
    grad = mass @ point - source.qfrc_smooth - jac.T @ source.efc_force
    direction = np.linalg.solve(hessian, -grad)
    ratios = {}
    for name, reference, field in (('Jaref', residual, 'Jaref'), ('efc_force', source.efc_force, 'efc_force'),
                                   ('Ma', mass @ point, 'qfrc_constraint'),
                                   ('qfrc_constraint', source.qfrc_constraint, 'qfrc_constraint'),
                                   ('Jv', jac @ direction, 'Jaref')):
        result = metrics.check_array(field, got[name], reference, *tols.lookup(KEY, field, 'chip'), np.float32)
        assert result.ok, result.line()
        ratios[name] = result.err / result.tol
    fields = metrics.check_newton_direction(raw, source, point, KEY, tols, 'chip',
                                            grad=got['grad'], search=got['search'])
    assert {field.field for field in fields} == {'newton:grad', 'newton:search'}
    for field in fields:
        assert field.ok, field.line()
        ratios[field.field] = field.err / field.tol
    system = got['H'].astype(float) + np.tril(got['H'], -1).T
    search, actual_grad = got['search'].astype(float), got['grad'].astype(float)
    condition = float(np.linalg.cond(hessian, np.inf))
    bound = BOUND * (abs(system) @ abs(search) + abs(actual_grad) + 1)
    ratios['backward'] = float(np.max(abs(system @ search + actual_grad) / bound))
    ratios['forward'] = float(np.max(abs(search - direction) / (BOUND * condition * (abs(direction) + 1))))
    ratios['projection'] = float(np.max(abs(got['Jv'] - jac @ search) / (BOUND * (abs(jac) @ abs(search) + 1))))
    assert max(ratios.values()) <= 1, ratios
    record = dict(efc_aref=target.tolist(), condition_inf=condition, ratios=ratios,
                  **{name: value.tolist() for name, value in got.items()})
    if previous is not None:
        delta = target - previous['efc_aref']
        expected = -jac.T @ (source.efc_D.astype(np.float32) * delta)
        np.testing.assert_array_equal(actual_grad - previous['grad'], expected)
        stale = metrics.check_newton_direction(raw, source, point, KEY, tols, 'chip', grad=previous['grad'],
                                               search=previous['search'])
        assert len(stale) == 2
        assert all(not field.ok and field.err > field.tol for field in stale)
        record['stale_ratios'] = {field.field: field.err / field.tol for field in stale}
        assert not np.array_equal(previous['Jv'], got['Jv'])
    return record


def measure():
    from neuron_sim.runtime import conv as _conv

    raw = mujoco.MjModel.from_xml_string(NEWTON_TARGET_SHIFT_XML)
    source = mujoco.MjData(raw)
    source.qfrc_applied[:] = (.5, -1)
    mujoco.mj_forward(raw, source)
    assert source.ne == source.nefc == 2
    mass = np.empty((2, 2))
    mujoco.mj_fullM(raw, source, mass)
    assert mass[0, 1] != 0
    model = loader.put_model(raw).cast(np.float32)
    probe = Probe(_build(model))
    assert probe.stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    points, shifts = np.array(list(CASES.values()), np.float32).transpose(1, 0, 2)
    launches = {}
    for count in (len(CASES), 1, 129):
        indices = (np.arange(count) + np.arange(count) // 128) % len(CASES)
        data = loader.put_data(raw, [source] * count, model, np.float32)
        data.qacc[:] = points[indices]
        history, launches[str(count)] = _sequence(probe, data, shifts[indices])
        if count == len(CASES):
            main = history
        else:
            for stage, result in history.items():
                for name, value in result.items():
                    np.testing.assert_array_equal(value, main[stage][name][indices], err_msg=f'{stage}/{name}')
    base = source.efc_aref.copy()
    tols = metrics.Tolerances.load()

    @harness_path()
    def check_case(case):
        lane = list(CASES).index(case)
        stages = {}
        previous = None
        for stage, sign in STAGES.items():
            got = {name: value[lane] for name, value in main[stage].items()}
            stages[stage] = _newton_target_shift_check(raw, source, mass, points[lane], base + sign * shifts[lane],
                                                       got, previous, tols)
            previous = stages[stage]
        return dict(qacc=points[lane].tolist(), stages=stages)

    report = dict(target='trn2', resources=probe.stats, launches=launches, mass=mass.tolist(),
                  efc_J=data.efc_J[0].tolist(), efc_D=data.efc_D[0].tolist(), qfrc_smooth=data.qfrc_smooth[0].tolist())
    return report, check_case


NEWTON_SPLIT_ROWS_XML = '''<mujoco>
  <option gravity="0 0 0" solver="Newton" jacobian="dense"><flag island="disable"/></option>
  <worldbody><body>
    <joint name="a" type="slide" axis="1 0 0"/>
    <joint name="b" type="slide" axis=".5 .8660254037844386 0"/>
    <geom mass="2" size=".1" contype="0" conaffinity="0"/>
  </body></worldbody>
  <equality>{}</equality>
</mujoco>'''
NEWTON_SPLIT_ROWS_CASES = {
    'halves': ((1, -.5), .5, 1, False),
    'unequal': ((-.75, .25), .125, 1, False),
    'opposite': ((.5, 1), .75, -1, False),
    'independent': ((-.5, -.25), .25, 1, True),
    'opposite_independent': ((.25, -.75), .375, -1, True),
    'zero_residual': ((.5, .5), .875, -1, True),
}


def _newton_split_rows_build(model, rows, fault=None):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    cx = _conv.Context(1)
    sizes = dict(M=(model.nC, 1), efc_J=(rows, model.nv), efc_D=(rows, 1), efc_active=(rows, 1),
                 efc_aref=(rows, 1), qacc=(model.nv, 1), qfrc_smooth=(model.nv, 1), qacc_smooth=(model.nv, 1))
    fields = {name: cx.temp(*size, nl.int32 if name == 'efc_active' else nl.float32) for name, size in sizes.items()}
    weights = fields['efc_D']
    if fault == 'omit':
        cx.issue('fill', weights.rows(1, 1), weights.rows(1, 1), 0.)
    elif fault == 'double':
        cx.issue('scale', weights.rows(0, 2), weights.rows(0, 2), 2.)
    state = _solver.emit_init_context(cx, model, fields)
    jac = fields['efc_J']
    ma, force, grad = _newton_trial_gradient.emit(cx, model, fields['M'], fields['qacc'], fields['qfrc_smooth'],
                                                 jac, state['efc_force'])
    mass = _newton_mass_base.emit_mass_base(cx, model, fields['M'])
    hessian = _newton_equality_curvature.emit_equality_curvature(
        cx, cx.binary('copy', mass), jac, weights, state['active'])
    if fault == 'cross':
        term = cx.temp(model.nv, model.nv)
        for left, right in ((0, 2), (2, 0)):
            cx.ops.append(('curvature_outer', term.ref(), jac.rows(left, 1).ref(), jac.rows(right, 1).ref()))
            cx.instructions['Vector'] += 1
            cx.issue('add', hessian, hessian, term)
    factor = cx.binary('copy', hessian)
    search = _newton_direction.emit(cx, factor, cx.binary('copy', grad))
    outputs = dict(mass=mass, Ma=ma, Jaref=state['Jaref'], efc_force=state['efc_force'], qfrc_constraint=force,
                   grad=grad, H=hessian, L=factor, search=search)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def chain(raw, jacobian, weights, mask, target, point, smooth, acceleration):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, arg in enumerate((raw, jacobian, weights, mask, target, point, smooth, acceleration)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _newton_equality_curvature.execute_ops(slots, ops, _solve_newton_iter.execute_ops)
        result = []
        for index in targets:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    segment = f'split_rows_{rows}' if fault is None else f'split_rows_{fault}'
    kernel = _conv.Kernel(segment, tuple(fields), tuple(outputs), 1, cx.instructions, cx.slot_bytes,
                          chain, shapes[:len(fields)], tuple(np.int32 if key == 'efc_active' else np.float32
                                                            for key in fields))
    return kernel, {name: tile.shape for name, tile in outputs.items()}


def _rows(case, split):
    point, fraction, sign, extra = NEWTON_SPLIT_ROWS_CASES[case]
    row = np.array([1., -.5])
    entries = [(row, 2., .25)]
    if split:
        entries = [(row, 2 * fraction, .25), (sign * row, 2 * (1 - fraction), sign * .25)]
    if extra:
        entries.append((np.array([.5, 1.]), 1.5, -.5))
    return np.array(point, np.float32), tuple(map(np.array, zip(*entries, strict=True)))


def _ratio(error, scale):
    return float(np.max(abs(error) / (BOUND * (scale + 1))))


def _curvature_ratio(system, mass, jac, weights):
    return _ratio(system - (mass + jac.T @ weights @ jac), abs(mass) + abs(jac.T) @ weights @ abs(jac))


@harness_path()
def _newton_split_rows_check(raw, source, point, got, tols):
    mass = np.empty((raw.nv, raw.nv))
    mujoco.mj_fullM(raw, source, mass)
    np.testing.assert_array_equal(got['mass'], mass.astype(np.float32))
    jac = source.efc_J.reshape(-1, raw.nv)
    weights = np.diag(source.efc_D)
    residual = jac @ point - source.efc_aref
    contribution = jac.T @ weights @ residual
    curvature = jac.T @ weights @ jac
    hessian = mass + curvature
    grad = mass @ point - source.qfrc_smooth + contribution
    direction = np.linalg.solve(hessian, -grad)
    condition = float(np.linalg.cond(hessian, np.inf))
    ratios = {}
    for name, expected, field in (('Jaref', residual, 'Jaref'), ('efc_force', -weights @ residual, 'efc_force'),
                                  ('qfrc_constraint', -contribution, 'qfrc_constraint'),
                                  ('Ma', mass @ point, 'qfrc_constraint')):
        result = metrics.check_array(field, got[name], expected, *tols.lookup(KEY, field, 'chip'), np.float32)
        assert result.ok, result.line()
        ratios[name] = result.err / result.tol
    fields = metrics.check_newton_direction(raw, source, point, KEY, tols, 'chip',
                                            grad=got['grad'], search=got['search'])
    assert {field.field for field in fields} == {'newton:grad', 'newton:search'}
    for field in fields:
        assert field.ok, field.line()
        ratios[field.field] = field.err / field.tol
    system, search, actual_grad = (got[name].astype(float) for name in ('H', 'search', 'grad'))
    ratios['H'] = _curvature_ratio(system, mass, jac, weights)
    ratios['grad'] = _ratio(actual_grad - grad, abs(mass) @ abs(point) + abs(source.qfrc_smooth)
                            + abs(jac.T) @ weights @ abs(residual))
    lower = np.tril(got['L']).astype(float)
    assert np.all(lower.diagonal() > 0)
    ratios['factor'] = _ratio(lower @ lower.T - system, abs(lower) @ abs(lower.T) + abs(system))
    ratios['backward'] = _ratio(system @ search + actual_grad, abs(system) @ abs(search) + abs(actual_grad))
    ratios['forward'] = _ratio(search - direction, abs(direction)) / condition
    assert max(ratios.values()) <= 1, ratios
    return dict(qacc=point.tolist(), qfrc_smooth=source.qfrc_smooth.tolist(), efc_J=jac.tolist(),
                efc_D=source.efc_D.tolist(), efc_aref=source.efc_aref.tolist(), condition_inf=condition, ratios=ratios,
                **{name: value.tolist() for name, value in got.items()})


def _source(raw, jac, weights, target):
    source = mujoco.MjData(raw)
    source.qfrc_applied[:] = (.5, -1)
    mujoco.mj_forward(raw, source)
    assert source.ne == source.nefc == len(weights)
    source.efc_J[:] = jac.ravel()
    source.efc_D[:] = weights
    source.efc_R[:] = 1 / weights
    source.efc_aref[:] = target
    return source


def newton_split_rows_measure():
    from neuron_sim.runtime import conv as _conv

    tols = metrics.Tolerances.load()
    records = {case: {} for case in NEWTON_SPLIT_ROWS_CASES}
    runs = {}
    for count in (1, 2, 3):
        raw = mujoco.MjModel.from_xml_string(NEWTON_SPLIT_ROWS_XML.format('<joint joint1="a" joint2="b"/>' * count))
        model = loader.put_model(raw).cast(np.float32)
        kernel, sizes = _newton_split_rows_build(model, count)
        probe = Probe(kernel)
        assert probe.stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        sources, points, labels = [], [], []
        for case in NEWTON_SPLIT_ROWS_CASES:
            for form in ('single', 'split'):
                point, (jac, weights, target) = _rows(case, form == 'split')
                if len(weights) != count:
                    continue
                sources.append(_source(raw, jac, weights, target))
                points.append(point)
                labels.append((case, form))
        launches = {}
        for size in (len(labels), 1, 129):
            lanes = (np.arange(size) + np.arange(size) // 128) % len(labels)
            data = loader.put_data(raw, [sources[index] for index in lanes], model, np.float32)
            data.qacc[:] = np.array(points)[lanes]
            values, events = _launch(probe, sizes, data)
            assert [event['nenv'] for event in events] == [min(128, size - start) for start in range(0, size, 128)]
            launches[str(size)] = events
            if size == len(labels):
                main = values
            else:
                for name, value in values.items():
                    np.testing.assert_array_equal(value, main[name][lanes], err_msg=name)
        runs[str(count)] = dict(resources=probe.stats, launches=launches, lanes=labels)
        for index, (case, form) in enumerate(labels):
            got = {name: value[index] for name, value in main.items()}
            records[case][form] = _newton_split_rows_check(raw, sources[index], points[index], got, tols)
    return dict(target='trn2', runs=runs, records=records)


@pytest.mark.parametrize('fault', ('omit', 'double', 'cross'))
@harness_path()
def test_rejects_fault(fault):
    point, (jac, weights, target) = _rows('opposite_independent', True)
    raw = mujoco.MjModel.from_xml_string(NEWTON_SPLIT_ROWS_XML.format('<joint joint1="a" joint2="b"/>' * len(weights)))
    model = loader.put_model(raw).cast(np.float32)
    source = _source(raw, jac, weights, target)
    data = loader.put_data(raw, [source], model, np.float32)
    data.qacc[:] = point
    kernel, sizes = _newton_split_rows_build(model, len(weights), fault)
    got, _ = _launch(Probe(kernel), sizes, data)
    mass = np.empty((raw.nv, raw.nv))
    mujoco.mj_fullM(raw, source, mass)
    assert _curvature_ratio(got['H'][0], mass, jac, np.diag(weights)) > 1
    results = metrics.check_newton_direction(raw, source, point, KEY, metrics.Tolerances.load(), 'chip',
                                             grad=got['grad'][0], search=got['search'][0])
    assert {result.field: result.ok for result in results} == {
        'newton:grad': fault == 'cross', 'newton:search': False}
