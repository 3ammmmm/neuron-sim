"""Trainium replay of raw CSR mass followed by two resident equality updates.

A persistent joint equality and a switching tendon limit on trn2.

Same-slot equality/limit transitions on trn2.

Replay a moving equality Jacobian on one trn2 Newton executable.

Two limit sets in one trn2 program, including a deliberately stale solve.

Equal forces from different limit impedances must not alias Newton directions.
"""

import hashlib
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.types import make_data_class
from tests.solver.newton.test_newton_mass_base import freeze, load
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

READS = ('M', 'efc_J', 'efc_D', 'efc_active')
Inputs = make_data_class(READS)
CASES = [(1, 'both'), (7, 'first'), (7, 'second'), (128, 'both'), (128, 'mixed'),
         (129, 'none'), (129, 'both'), (129, 'mixed')]


def build(model, segment='newton_base'):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    cx = _conv.Context(1)
    raw = cx.temp(model.nC, 1)
    jac = cx.temp(2, model.nv)
    diagonal = cx.temp(2, 1)
    active = cx.temp(2, 1, nl.int32)
    mass = _newton_mass_base.emit_mass_base(cx, model, raw)
    base = cx.temp(model.nv, model.nv)
    cx.issue('copy', base, mass)
    result = _newton_equality_curvature.emit_equality_curvature(cx, mass, jac, diagonal, active)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = base.slot, result.slot
    cx.instructions['DMA'] += 6

    @nki.jit
    def kernel(matrix, jacobian, weights, mask):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate((matrix, jacobian, weights, mask)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _newton_equality_curvature.execute_ops(slots, ops)
        values = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=values[index], src=slots[slot])
        return values[0], values[1]

    return _conv.Kernel(segment, READS, ('base', 'curvature'), 1, cx.instructions, cx.peak, kernel,
                        shapes[:4], (np.float32, np.float32, np.float32, np.int32))


def inputs(raw, nenv, mode, reverse=False):
    env = np.arange(nenv, dtype=np.float32)
    jac = np.zeros((nenv, 2, 4), np.float32)
    jac[:, 0, :2] = [1.25, -.75]
    jac[:, 1, :2] = [.6, 1.3]
    jac[:, 0, 0] += env / 300
    diagonal = np.stack((.7 + env / 200, 1.1 + env / 400), axis=1)
    masks = {'both': [1, 1], 'first': [1, 0], 'second': [0, 1], 'none': [0, 0]}
    if mode == 'mixed':
        active = np.array(list(masks.values()), bool)[np.arange(nenv) % 4]
    else:
        active = np.broadcast_to(np.array(masks[mode], bool), (nenv, 2))
    order = slice(None, None, -1 if reverse else 1)
    return Inputs(nenv=nenv, dtype=np.float32, M=raw[:nenv], efc_J=jac[:, order], efc_D=diagonal[:, order],
                  efc_active=active[:, order])


def run_chip(model, program, data):
    from neuron_sim.runtime import device as _device

    packed = _device.DeviceData(data.nenv, data.dtype, {}, {}, {})
    batches = list(program.batches(data))
    for index, name in enumerate(program.reads):
        packed.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name in program.writes:
        packed.fields[name] = ((1, model.nv, model.nv), np.dtype(np.float32))
        packed.tensors[name] = [None] * len(batches)
    launches = []
    _device._launch(model, packed, program, launches)
    assert [item['executed'] for item in launches] == ['chip'] * ((data.nenv + 127) // 128)
    assert sum(item['nenv'] for item in launches) == data.nenv
    return tuple(_device.read_field(packed, name)[:, 0] for name in program.writes), launches


def check(model, data, actual):
    base, result = actual
    expected = mass_base(model, data)
    np.testing.assert_array_equal(base, expected, strict=True, err_msg='mass mismatch')
    assert np.all(expected[:, 0, 1] != 0) and np.all(expected[:, 0, 2] != 0)
    numpy_ref = equality_curvature(expected, data.efc_J, data.efc_D, data.efc_active)
    terms = np.zeros((*data.efc_active.shape, model.nv, model.nv), np.float64)
    for env, row in np.argwhere(data.efc_active):
        jac = data.efc_J[env, row].astype(np.float64)
        terms[env, row] = data.efc_D[env, row] * np.outer(jac, jac)
    reference = expected + terms.sum(axis=1)
    bound = 16 * np.finfo(np.float32).eps * (np.abs(expected.astype(np.float64)) + np.abs(terms).sum(axis=1) + 1)
    assert result.dtype == np.float32 and result.shape == reference.shape and np.isfinite(result).all()
    ratios = {'mass_base': 0.0}
    for name, target in [('equality_curvature', numpy_ref), ('outer', reference)]:
        error = np.abs(result.astype(np.float64) - target)
        ratios[name] = float((error / bound).max())
        assert ratios[name] <= 1, f'curvature mismatch: {ratios}'
    untouched = ~np.any((data.efc_J != 0) & data.efc_active[..., None], axis=1)
    keep = untouched[:, :, None] | untouched[:, None, :]
    np.testing.assert_array_equal(result[keep].view(np.uint32), expected[keep].view(np.uint32))
    return ratios


def replay(model, raw, nenv, mode):
    program = build(model)
    records = []
    for reverse in (False, True):
        data = inputs(raw, nenv, mode, reverse)
        actual, launches = run_chip(model, program, data)
        ratios = check(model, data, actual)
        records.append(dict(reverse=reverse, batches=[item['nenv'] for item in launches], ratios=ratios,
                            chip_seconds=[item['seconds'] for item in launches],
                            sha256=[hashlib.sha256(matrix.tobytes()).hexdigest() for matrix in actual]))
        if not reverse:
            original = actual
        else:
            np.testing.assert_array_equal(actual[1], original[1])
    return dict(nenv=nenv, mask=mode, runs=records, last_env={
        name: matrix[-1].tolist() for name, matrix in zip(program.writes, original, strict=True)})


def sample(folder):
    path = folder / 'mass.npz'
    freeze(path, 129)
    model, data = load(path)
    return model, data.M


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    return sample(tmp_path_factory.mktemp('newton_base'))


@pytest.mark.parametrize(('nenv', 'mode'), CASES)
def test_assembly(source, nenv, mode):
    replay(*source, nenv, mode)


@pytest.mark.parametrize('fault', ['diagonal_only', 'double_add'])
def test_rejects_fault(source, monkeypatch, fault):
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    model, raw = source
    data = inputs(raw, 129, 'both')
    if fault == 'diagonal_only':
        emit = _newton_mass_base.emit_mass_base

        def diagonal_only(cx, model, matrix):
            mass = emit(cx, model, matrix)
            for row in range(model.nv):
                for col in range(model.nv):
                    if row != col:
                        cell = mass.rows(row, 1).cols(col)
                        cx.issue('fill', cell, cell, 0.)
            return mass

        monkeypatch.setattr(_newton_mass_base, 'emit_mass_base', diagonal_only)
        message = 'mass mismatch'
    else:
        emit = _newton_equality_curvature.emit_equality_curvature

        def double_add(*args):
            emit(*args)
            return emit(*args)

        monkeypatch.setattr(_newton_equality_curvature, 'emit_equality_curvature', double_add)
        message = 'curvature mismatch'
    actual, _ = run_chip(model, build(model, fault), data)
    with pytest.raises(AssertionError, match=message):
        check(model, data, actual)


NEWTON_SHARED_LIMIT_XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <default><joint type="slide"/></default>
  <worldbody><body>
    <joint name="a" axis="1 0 0"/><joint name="b" axis=".5 .8660254037844386 0"/>
    <joint name="c" axis=".5 0 .8660254037844386"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  <tendon><fixed range="-1 0" solreflimit="-2 -1" solimplimit=".5 .5 .001">
    <joint joint="a" coef="1"/><joint joint="c" coef="1"/>
  </fixed></tendon>
  <equality><joint joint1="a" joint2="b" solimp=".5 .5 .001"/></equality>
</mujoco>'''
POINTS = {'on': (.25, -.5, 1), 'off': (.25, -.5, -3), 'control': (.25, 1, -3)}
PATHS = (('on', 'off', 'on', 'off', 'control'), ('off', 'on', 'off', 'control', 'off'))
BOUND = 16 * float(np.finfo(np.float32).eps)


def _build(model):
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    context = _conv.Context(1)
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    vector = (model.nv, 1)
    shapes = dict(M=(model.nC, 1), efc_J=(rows, model.nv), efc_D=(rows, 1), efc_active=(rows, 1),
                  efc_aref=(rows, 1), qfrc_smooth=vector, qacc_smooth=vector, qacc=vector)
    inputs = {name: context.temp(*shape, nl.int32 if name == 'efc_active' else nl.float32)
              for name, shape in shapes.items()}
    state = _solver.emit_init_context(context, model, inputs)
    outputs = {name: state[name] for name in ('Ma', 'Jaref', 'efc_force', 'qfrc_constraint')}
    outputs['row_active'] = state['active']
    outputs['mass'] = _newton_mass_base.emit_mass_base(context, model, inputs['M'])
    grad = context.binary('sub', state['Ma'], inputs['qfrc_smooth'])
    context.issue('sub', grad, grad, state['qfrc_constraint'])
    outputs['grad'] = grad
    empty = context.temp(rows, 1, nl.int32)
    context.issue('fill', empty, empty, 0)
    for prefix, mask in (('', state['active']), ('drop_', empty), ('stale_', inputs['efc_active'])):
        matrix = _solve_newton_iter.emit_hessian(context, model, dict(inputs, active=mask))
        lower = context.binary('copy', matrix)
        inverse, failed = _chol.emit_factor(context, lower)
        mgrad = context.binary('copy', grad)
        _chol.emit_solve(context, lower, inverse, mgrad)
        outputs.update({prefix + 'H': matrix, prefix + 'L': lower, prefix + 'failed': failed,
                        prefix + 'search': context.binary('neg', mgrad)})
        if not prefix:
            outputs['Mgrad'] = mgrad
    sources = tuple(tile.slot for tile in inputs.values())
    targets = tuple(tile.slot for tile in outputs.values())
    context.instructions['DMA'] += len(sources) + len(targets)
    leaf = solve_newton._leaf(tuple(context.shapes), tuple(context.dtypes), context.slot_bytes,
                              sources, targets, tuple(context.ops))
    kernel = _conv.Kernel('shared_limit', tuple(inputs), tuple(outputs), 1, context.instructions,
                          context.slot_bytes, leaf, tuple(context.shapes[index] for index in sources),
                          tuple(np.int32 if name == 'efc_active' else np.float32 for name in inputs))
    return Probe(kernel), {name: tile.shape for name, tile in outputs.items()}


def _curvature(actual, mass, terms):
    bound = BOUND * (1 + abs(mass) + abs(terms).sum(axis=0))
    ratio = np.max(abs(actual - np.tril(mass + terms.sum(axis=0))) / bound)
    assert ratio <= 1, f'curvature error/bound={ratio}'
    np.testing.assert_array_equal(np.triu(actual, 1), 0)
    return float(ratio)


def _system(got, prefix=''):
    lower = got[prefix + 'H'].astype(float)
    matrix = lower + np.tril(lower, -1).T
    search = got[prefix + 'search'].astype(float)
    grad = got['grad'].astype(float)
    assert not got[prefix + 'failed'].item()
    bound = BOUND * (abs(matrix) @ abs(search) + abs(grad) + 1)
    ratio = float(np.max(abs(matrix @ search + grad) / bound))
    assert ratio <= 1
    return ratio


@harness_path()
def _score(mjm, source, slots, mass, name, got, table):
    point = np.array(POINTS[name], 'f')
    jac = source.efc_J.reshape(2, 3)
    residual = jac @ point - source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    active = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(active, [True, name == 'on'])
    assert min(abs(residual)) > .5

    def expand(values):
        padded = np.zeros_like(got['row_active'], dtype=values.dtype)
        padded[slots] = values
        return padded

    np.testing.assert_array_equal(got['row_active'], expand(active))
    np.testing.assert_array_equal(got['mass'], mass.astype('f'))
    terms = (source.efc_D * active)[:, None, None] * jac[:, :, None] * jac[:, None, :]
    matrix = mass + terms.sum(axis=0)
    ratios = dict(H=_curvature(got['H'], mass, terms), residual=_system(got))
    rhs = source.qfrc_smooth + source.qfrc_constraint - mass @ point
    solution = np.linalg.solve(matrix, rhs)
    forward = BOUND * np.linalg.cond(matrix, np.inf) * (abs(solution) + 1)
    ratios['forward'] = float(np.max(abs(got['search'] - solution) / forward))
    floor, tol = table.lookup('solve_m', 'solve_m_residual', 'chip')
    backward = metrics.backward_error(matrix[None], got['search'][None], rhs[None])
    ratios['backward'] = float(backward.max() / (floor * tol))
    for field, expected in dict(Ma=mass @ point, Jaref=expand(residual), efc_force=expand(source.efc_force),
                                qfrc_constraint=source.qfrc_constraint, L=np.linalg.cholesky(matrix)).items():
        segment, row = ('solve_m', 'solve_m_residual') if field == 'L' else (KEY, field)
        floor, tol = table.lookup(segment, 'qfrc_constraint' if field == 'Ma' else row, 'chip')
        ratios[field] = float(np.max(abs(got[field] - expected) / (abs(expected) + floor)) / tol)
    np.testing.assert_array_equal(np.triu(got['L'], 1), 0)
    checks = metrics.check_newton_direction(mjm, source, point, KEY, table, 'chip', grad=got['grad'],
                                             search=got['search'], Mgrad=got['Mgrad'])
    assert {check.field for check in checks} == {'newton:grad', 'newton:search', 'newton:Mgrad'}
    for check in checks:
        assert check.ok, check.line()
        ratios[check.field] = check.err / check.tol
    assert max(ratios.values()) <= 1, ratios
    faults = {}
    if name != 'on':
        for fault in ('drop', 'stale'):
            with pytest.raises(AssertionError, match='curvature error'):
                _curvature(got[fault + '_H'], mass, terms)
            rejected, = metrics.check_newton_direction(mjm, source, point, KEY, table, 'chip',
                                                        search=got[fault + '_search'])
            assert not rejected.ok and rejected.err > rejected.tol
            faults[fault] = dict(error=rejected.err, tolerance=rejected.tol, residual=_system(got, fault + '_'))
    return dict(qacc=point.tolist(), outputs={key: value.tolist() for key, value in got.items()},
                error_over_bound=ratios, rejected=faults)


def measure():
    mjm = mujoco.MjModel.from_xml_string(NEWTON_SHARED_LIMIT_XML)
    source = mujoco.MjData(mjm)
    source.qpos[:] = .125
    source.qfrc_applied[:] = (.5, -1, 2)
    mujoco.mj_forward(mjm, source)
    mass = np.empty((3, 3))
    mujoco.mj_fullM(mjm, source, mass)
    assert np.linalg.eigvalsh(mass).min() > 0 and np.all(mass != 0)
    np.testing.assert_array_equal(source.efc_J.reshape(2, 3), [[1, -1, 0], [-1, 0, -1]])
    model = loader.put_model(mjm).cast(np.float32)
    slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
    data = loader.put_data(mjm, [source], model, np.float32)
    probe, sizes = _build(model)
    table = metrics.Tolerances.load()
    samples, runs = {}, []
    for count in (1, 131):
        shared = {key: np.repeat(getattr(data, key), count, axis=0) for key in probe.kernel.reads if key != 'qacc'}
        for step in range(len(PATHS[0])):
            names = np.array([PATHS[(env + env // 128) % 2][step] for env in range(count)])
            points = np.array([POINTS[name] for name in names], 'f')
            actual, launches = _launch(probe, sizes, SimpleNamespace(nenv=count, qacc=points, **shared))
            assert [event['nenv'] for event in launches] == ([1] if count == 1 else [128, 3])
            for name in np.unique(names):
                indices = np.flatnonzero(names == name)
                got = {key: value[indices[0]] for key, value in actual.items()}
                if name not in samples:
                    samples[str(name)] = _score(mjm, source, slots, mass, name, got, table)
                for key, value in actual.items():
                    reference = np.asarray(samples[name]['outputs'][key], dtype=value.dtype)
                    expected = np.broadcast_to(reference, (len(indices), *reference.shape))
                    np.testing.assert_array_equal(value[indices], expected)
            runs.append(dict(nenv=count, step=step, lanes=names.tolist(), launches=launches))
    return dict(target='trn2', core=0, resources=probe.stats, slots=slots.tolist(), samples=samples, runs=runs,
                inputs={key: getattr(data, key)[0].tolist() for key in shared})


NEWTON_ROW_KIND_XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <default><joint type="slide" solreflimit="-2 -1" solimplimit=".5 .5 .001"/></default>
  <worldbody><body>
    <joint name="a" axis="1 0 0" {limit}/>
    <joint name="b" axis=".5 .8660254037844386 0" range="0 1"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  {equality}
</mujoco>'''
EQUALITY = '''<equality>
  <joint joint1="a" solref="-3 -1" solimp=".75 .75 .001"/>
  <joint joint1="b" active="false"/>
</equality>'''
STEPS = {'eq': (2, -.5), 'off': (2, -.5), 'on': (-1, -.5), 'back': (1.5, .25)}
HISTORY = ('H', 'L', 'inverse')


def _snapshots(equality):
    xml = NEWTON_ROW_KIND_XML.format(limit='' if equality else 'range="0 1"', equality=EQUALITY if equality else '')
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm).cast(np.float32)
    layout = layout_constraint.make_constraint_layout(model)
    assert (model.nv, model.nC, layout.nefc_max, layout.ne) == (2, 3, 4, 2 if equality else 0)
    sources = []
    for neighbor in (False, True):
        source = mujoco.MjData(mjm)
        source.qpos[:] = (.25, -.125) if neighbor else (-.125, .25)
        source.qfrc_applied[:] = (-1, 2) if neighbor else (.5, -1)
        if equality:
            source.eq_active[:] = [not neighbor, False]
        mujoco.mj_forward(mjm, source)
        assert source.nefc == 1
        slot = 2 if neighbor else 0
        np.testing.assert_array_equal(layout_constraint._destinations(mjm, source, model, layout), [slot])
        kind = mujoco.mjtConstraint
        expected = kind.mjCNSTR_EQUALITY if equality and not neighbor else kind.mjCNSTR_LIMIT_JOINT
        assert source.efc_type[0] == layout.efc_type[slot] == expected
        sources.append(source)
    data = loader.put_data(mjm, sources, model, np.float32)
    np.testing.assert_array_equal(data.efc_active, [[1, 0, 0, 0], [0, 0, 1, 0]])
    return mjm, model, sources, data


def _newton_row_kind_build(model):
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    context = _conv.Context(1)
    shapes = dict(M=(3, 1), efc_J=(4, 2), efc_D=(4, 1), efc_active=(4, 1), efc_aref=(4, 1),
                  qfrc_smooth=(2, 1), qacc_smooth=(2, 1), qacc=(2, 1), H=(2, 2), L=(2, 2), inverse=(2, 1))
    inputs = {key: context.temp(*shape, nl.int32 if key == 'efc_active' else nl.float32)
              for key, shape in shapes.items()}
    state = _solver.emit_init_context(context, model, inputs)
    matrix = _solve_newton_iter.emit_hessian(context, model, dict(inputs, active=state['active']))
    grad = context.binary('sub', state['Ma'], inputs['qfrc_smooth'])
    context.issue('sub', grad, grad, state['qfrc_constraint'])
    lower = context.binary('copy', matrix)
    inverse, failed = _chol.emit_factor(context, lower)
    mgrad = context.binary('copy', grad)
    _chol.emit_solve(context, lower, inverse, mgrad)
    direction = _newton_direction.emit(context, context.binary('copy', matrix), context.binary('copy', grad))
    old_matrix = _newton_direction.emit(context, inputs['H'], context.binary('copy', grad))
    old_factor = context.binary('neg', grad)
    _chol.emit_solve(context, inputs['L'], inputs['inverse'], old_factor)
    outputs = {key: state[key] for key in ('Ma', 'Jaref', 'efc_force', 'qfrc_constraint')}
    outputs.update(row_active=state['active'], mass=_newton_mass_base.emit_mass_base(context, model, inputs['M']),
                   current_H=matrix, current_L=lower, current_inverse=inverse, failed=failed, grad=grad,
                   Mgrad=mgrad, search=direction, old_matrix=old_matrix, old_factor=old_factor)
    reads = tuple(tile.slot for tile in inputs.values())
    writes = tuple(tile.slot for tile in outputs.values())
    context.instructions['DMA'] += len(reads) + len(writes)
    leaf = solve_newton._leaf(tuple(context.shapes), tuple(context.dtypes), context.slot_bytes,
                              reads, writes, tuple(context.ops))
    kernel = _conv.Kernel('row_kind', tuple(inputs), tuple(outputs), 1, context.instructions,
                          context.slot_bytes, leaf, tuple(context.shapes[index] for index in reads),
                          tuple(np.int32 if key == 'efc_active' else np.float32 for key in inputs))
    return Probe(kernel), {key: tile.shape for key, tile in outputs.items()}


@harness_path()
def _newton_row_kind_score(mjm, source, point, slot, active, got, table, faults):
    mass = np.empty((2, 2))
    mujoco.mj_fullM(mjm, source, mass)
    np.testing.assert_array_equal(got['mass'], mass.astype(np.float32))
    jac = source.efc_J.reshape(1, 2)
    residual = jac @ point - source.efc_aref
    assert abs(residual[0]) > .25
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    assert (source.efc_state[0] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC) == active
    mask = np.arange(4) == slot
    np.testing.assert_array_equal(got['row_active'], mask & active)
    for field in ('efc_force', 'Jaref'):
        np.testing.assert_array_equal(got[field][~mask], 0)
    terms = (source.efc_D * active)[:, None, None] * jac[:, :, None] * jac[:, None, :]
    matrix = mass + terms.sum(axis=0)
    lower = np.linalg.cholesky(matrix)
    condition = float(np.linalg.cond(matrix, np.inf))
    rhs = source.qfrc_smooth + source.qfrc_constraint - mass @ point
    solution = np.linalg.solve(matrix, rhs)
    ratios = dict(H=_curvature(got['H'], mass, terms), residual=_system(got))
    ratios['forward'] = float(np.max(abs(got['search'] - solution) / (BOUND * condition * (abs(solution) + 1))))
    floor, tol = table.lookup('solve_m', 'solve_m_residual', 'chip')
    backward = metrics.backward_error(matrix[None], got['search'][None], rhs[None])
    ratios['backward'] = float(backward.max() / (floor * tol))
    np.testing.assert_array_equal(np.triu(got['L'], 1), 0)
    np.testing.assert_array_equal(got['search'], -got['Mgrad'])
    for field, expected in dict(Ma=mass @ point, Jaref=mask * residual, efc_force=mask * source.efc_force,
                                qfrc_constraint=source.qfrc_constraint, L=lower, inverse=1 / lower.diagonal()).items():
        if field == 'L':
            floor, tol = table.lookup('solve_m', 'solve_m_residual', 'chip')
        elif field == 'inverse':
            floor, tol = 1, BOUND
        else:
            floor, tol = table.lookup(KEY, 'qfrc_constraint' if field == 'Ma' else field, 'chip')
        ratios[field] = float(np.max(abs(got[field] - expected) / (abs(expected) + floor)) / tol)
    checks = metrics.check_newton_direction(mjm, source, point, KEY, table, 'chip', grad=got['grad'],
                                             search=got['search'], Mgrad=got['Mgrad'])
    assert {check.field for check in checks} == {'newton:grad', 'newton:search', 'newton:Mgrad'}
    for check in checks:
        assert check.ok, check.line()
        ratios[check.field] = check.err / check.tol
    assert max(ratios.values()) <= 1, ratios
    rejected = {}
    for fault, values in faults.items():
        checks = metrics.check_newton_direction(mjm, source, point, KEY, table, 'chip', **values)
        for check in checks:
            assert not check.ok and check.err > check.tol, check.line()
            rejected[fault + ':' + check.field] = dict(error=check.err, tolerance=check.tol)
    return dict(kind=int(source.efc_type[0]), slot=slot, condition=condition, error_over_bound=ratios,
                outputs={key: value.tolist() for key, value in got.items()}, rejected=rejected)


def _run(program, inputs):
    actual, launches = _launch(*program, SimpleNamespace(nenv=len(inputs['M']), **inputs))
    return {key.removeprefix('current_'): value for key, value in actual.items()}, launches


def newton_row_kind_measure():
    snapshots = {kind: _snapshots(kind == 'eq') for kind in ('eq', 'limit')}
    programs = {kind: _newton_row_kind_build(snapshot[1]) for kind, snapshot in snapshots.items()}
    table = metrics.Tolerances.load()
    runs = []
    for count in (1, 131):
        lanes = np.arange(count) % 2
        identity = np.broadcast_to(np.eye(2, dtype='f'), (count, 2, 2)).copy()
        history = dict(H=identity, L=identity, inverse=np.ones((count, 2), 'f'))
        previous = None
        for step, point in STEPS.items():
            kind = 'eq' if step in ('eq', 'back') else 'limit'
            mjm, _, sources, data = snapshots[kind]
            program = programs[kind]
            inputs = {key: getattr(data, key)[lanes] for key in program[0].kernel.reads
                      if key not in HISTORY and key != 'qacc'}
            inputs['qacc'] = np.array([point, (.75, -2)], 'f')[lanes]
            actual, launches = _run(program, inputs | history)
            assert [event['nenv'] for event in launches] == ([1] if count == 1 else [128, 3])
            faults = {}
            if previous:
                for name in ('old_matrix', 'old_factor'):
                    faults[name] = dict(search=actual[name][0])
                    _system(dict(H=history['H'][0], grad=actual['grad'][0], search=actual[name][0],
                                 failed=actual['failed'][0]))
                np.testing.assert_array_equal(actual['old_matrix'], actual['old_factor'])
            wrong_launches = []
            if step != 'on':
                other = programs['limit' if kind == 'eq' else 'eq']
                wrong, wrong_launches = _run(other, inputs | history)
                assert wrong['row_active'][0, 0] != actual['row_active'][0, 0]
                faults['wrong_kind'] = dict(grad=wrong['grad'][0], search=wrong['search'][0])
            samples = []
            for lane in range(min(count, 2)):
                got = {key: value[lane] for key, value in actual.items()}
                for key, value in actual.items():
                    group = value[lanes == lane]
                    np.testing.assert_array_equal(group, np.broadcast_to(got[key], group.shape))
                sample = _newton_row_kind_score(mjm, sources[lane], inputs['qacc'][lane], 2 * lane,
                                                lane == 1 or step != 'off', got, table, {} if lane else faults)
                sample['inputs'] = {key: value[lane].tolist() for key, value in inputs.items()}
                samples.append(sample)
            runs.append(dict(nenv=count, step=step, previous=previous, layout=kind, launches=launches,
                             wrong_kind_launches=wrong_launches, samples=samples))
            history = {key: actual[key] for key in HISTORY}
            previous = step
    return dict(target='trn2', core=0, lane_rule='env % 2', runs=runs,
                resources={key: probe.stats for key, (probe, _) in programs.items()})


NEWTON_COLUMN_SUPPORT_XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <default><joint type="slide"/></default>
  <worldbody><body>
    <joint name="left" axis=".5 .8660254037844386 0"/><joint name="middle" axis="1 0 0"/>
    <joint name="right" axis=".5 0 .8660254037844386"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  <equality><joint joint1="left" joint2="middle" solimp=".5 .5 .001"/></equality>
</mujoco>'''
NEWTON_COLUMN_SUPPORT_POINTS = ((1, -.5, 2), (-1, .25, .5), (.5, 1, -2), (2, 0, -1),
                                (-.25, -1, .75), (1, .5, 1), (-2, 1, -2), (0, -1, -1.5))
NEWTON_COLUMN_SUPPORT_PATHS = ((0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0))


def _newton_column_support_build(model):
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    context = _conv.Context(1)
    vector = (model.nv, 1)
    shapes = dict(M=(model.nC, 1), efc_J=(1, model.nv), efc_D=(1, 1), efc_active=(1, 1),
                  efc_aref=(1, 1), qfrc_smooth=vector, qacc_smooth=vector, qacc=vector)
    types = tuple(np.int32 if name == 'efc_active' else np.float32 for name in shapes)
    inputs = {name: context.temp(*shape, nl.int32 if name == 'efc_active' else nl.float32)
              for name, shape in shapes.items()}
    state = _solver.emit_init_context(context, model, inputs)
    mass = _newton_mass_base.emit_mass_base(context, model, inputs['M'])
    matrix = _solve_newton_iter.emit_hessian(context, model, {**inputs, **state})
    lower = context.binary('copy', matrix)
    inverse, failed = _chol.emit_factor(context, lower)
    grad = context.binary('sub', state['Ma'], inputs['qfrc_smooth'])
    context.issue('sub', grad, grad, state['qfrc_constraint'])
    search = context.binary('neg', grad)
    _chol.emit_solve(context, lower, inverse, search)
    outputs = dict(mass=mass, row_active=state['active'], H=matrix, L=lower, failed=failed, grad=grad, search=search)
    sources = tuple(tile.slot for tile in inputs.values())
    targets = tuple(tile.slot for tile in outputs.values())
    context.instructions['DMA'] += len(sources) + len(targets)
    leaf = solve_newton._leaf(tuple(context.shapes), tuple(context.dtypes), context.slot_bytes,
                              sources, targets, tuple(context.ops))
    kernel = _conv.Kernel('column_support', tuple(inputs), tuple(outputs), 1, context.instructions,
                          context.slot_bytes, leaf, tuple(context.shapes[index] for index in sources), types)
    return Probe(kernel), {name: tile.shape for name, tile in outputs.items()}


def _source(joint):
    mjm = mujoco.MjModel.from_xml_string(NEWTON_COLUMN_SUPPORT_XML)
    mjm.eq_obj1id[0] = joint
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = (.5, -1, 2)
    mujoco.mj_forward(mjm, source)
    assert mjm.nv == 3 and source.nefc == source.ne == 1 and source.efc_id[0] == 0
    assert source.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    np.testing.assert_array_equal(np.flatnonzero(source.efc_J), sorted((joint, 1)))
    mass = np.empty((3, 3))
    mujoco.mj_fullM(mjm, source, mass)
    assert np.linalg.eigvalsh(mass).min() > 0 and np.all(mass != 0)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    return SimpleNamespace(mjm=mjm, source=source, mass=mass, model=model, data=data)


@harness_path()
def _newton_column_support_check(problem, point, got, table, previous):
    source, mass = problem.source, problem.mass
    jac = source.efc_J
    term = source.efc_D[0] * np.outer(jac, jac)
    hessian = mass + term
    np.testing.assert_array_equal(got['mass'], mass.astype('f'))
    np.testing.assert_array_equal(got['row_active'], [1])
    ratios = dict(curvature=_curvature(got['H'], mass, term[None]))
    untouched = np.tril(term == 0)
    np.testing.assert_array_equal(got['H'][untouched], got['mass'][untouched])
    floor, tol = table.lookup('solve_m', 'solve_m_residual', 'chip')
    factor = np.linalg.cholesky(hessian)
    ratios['factor'] = float(np.max(abs(got['L'] - factor) / (abs(factor) + floor)) / tol)
    np.testing.assert_array_equal(np.triu(got['L'], 1), 0)
    fields = metrics.check_newton_direction(problem.mjm, source, point, KEY, table, 'chip',
                                            search=got['search'], grad=got['grad'])
    assert {field.field for field in fields} == {'newton:grad', 'newton:search'}
    for field in fields:
        assert field.ok, field.line()
        ratios[field.field] = field.err / field.tol
    ratios['residual'] = _system(got)
    condition = float(np.linalg.cond(hessian, np.inf))
    force = source.efc_D[0] * (source.efc_aref[0] - jac @ point)
    reference = np.linalg.solve(hessian, source.qfrc_smooth + jac * force - mass @ point)
    ratios['forward'] = float(np.max(abs(got['search'] - reference) / (BOUND * condition * (1 + abs(reference)))))
    assert max(ratios.values()) <= 1, ratios
    rejected = {}
    if previous is not None:
        old = (2, 1) if jac[0] else (1, 0)
        for fault, value in [('retained', previous['H'][old]), ('cleared', 0.)]:
            bad = got['H'].copy()
            bad[old] = value
            with pytest.raises(AssertionError, match='curvature error'):
                _curvature(bad, mass, term[None])
            rejected[fault] = float(value)
        stale, = metrics.check_newton_direction(problem.mjm, source, point, KEY, table, 'chip', grad=previous['grad'])
        assert stale.field == 'newton:grad' and not stale.ok and stale.err > stale.tol
        rejected['previous_grad_ratio'] = stale.err / stale.tol
    return dict(outputs={name: value.tolist() for name, value in got.items()}, ratios=ratios,
                condition_inf=condition, rejected=rejected)


def newton_column_support_measure():
    problems = [_source(0), _source(2)]
    first, second = problems
    np.testing.assert_array_equal(first.mass, second.mass)
    np.testing.assert_array_equal(first.source.efc_D, second.source.efc_D)
    probe, sizes = _newton_column_support_build(first.model)
    table = metrics.Tolerances.load()
    shared = {}
    for name in probe.kernel.reads:
        if name not in ('efc_J', 'qacc'):
            shared[name] = getattr(first.data, name)
            np.testing.assert_array_equal(shared[name], getattr(second.data, name))
    jacobians = np.concatenate([problem.data.efc_J for problem in problems])
    points = np.array(NEWTON_COLUMN_SUPPORT_POINTS, 'f')
    paths = np.array([NEWTON_COLUMN_SUPPORT_PATHS[index % len(NEWTON_COLUMN_SUPPORT_PATHS)]
                      for index in range(len(points))])
    runs, records, history = [], [[] for _ in points], []
    for count in (len(points), 1, 129):
        lanes = (np.arange(count) + np.arange(count) // 128) % len(points)
        fixed = {key: np.repeat(value, count, axis=0) for key, value in shared.items()}
        for step, support in enumerate(paths.T):
            inputs = SimpleNamespace(nenv=count, qacc=points[lanes], efc_J=jacobians[support[lanes]], **fixed)
            actual, launches = _launch(probe, sizes, inputs)
            assert sum(event['nenv'] for event in launches) == count
            runs.append(dict(nenv=count, step=step, lanes=lanes.tolist(), launches=launches))
            if count != len(points):
                for name, values in actual.items():
                    np.testing.assert_array_equal(values, history[step][name][lanes], err_msg=name)
                continue
            for lane, index in enumerate(support):
                got = {name: values[lane] for name, values in actual.items()}
                previous = None
                if step and index != paths[lane, step - 1]:
                    previous = {name: values[lane] for name, values in history[-1].items()}
                record = _newton_column_support_check(problems[index], points[lane], got, table, previous)
                records[lane].append(dict(support=int(index), **record))
            history.append(actual)
    return dict(target='trn2', resources=probe.stats, inputs={key: value[0].tolist() for key, value in shared.items()},
                jacobians=jacobians.tolist(), points=points.tolist(), records=records, runs=runs)


KEY = 'solve_newton@training'
XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <default><joint type="slide" range="-1 0" solreflimit="-2 -1" solimplimit=".5 .5 .001"/></default>
  <worldbody><body>
    <joint name="first" axis="1 0 0"/><joint name="second" axis=".5 .8660254037844386 0"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  <tendon><fixed range="-1 0" solreflimit="-2 -1" solimplimit=".5 .5 .001">
    <joint joint="first" coef="1"/><joint joint="second" coef="1"/>
  </fixed></tendon>
</mujoco>'''
NEWTON_ACTIVE_FACTOR_CHAIN_POINTS = {'100': (1, -3), '010': (-3, 1), '101': (2, -1), '011': (-1, 2), '111': (1, 1),
                                     '000': (-2, -2)}
NEWTON_ACTIVE_FACTOR_CHAIN_CASES = ('100-010', '010-100', '101-011', '011-101', '111-000', '000-111', '100-011',
                                    '010-101')


def _newton_active_factor_chain_build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    cx = _conv.Context(1)
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    sizes = dict(M=(model.nC, 1), efc_J=(rows, model.nv), efc_D=(rows, 1), efc_active=(rows, 1),
                 efc_aref=(rows, 1), qfrc_smooth=(model.nv, 1), qacc_smooth=(model.nv, 1),
                 first=(model.nv, 1), second=(model.nv, 1))
    fields = {key: cx.temp(*size, nl.int32 if key == 'efc_active' else nl.float32) for key, size in sizes.items()}
    outputs = {'mass': _newton_mass_base.emit_mass_base(cx, model, fields['M'])}
    factors = []
    for prefix in ('first', 'second'):
        state = _solver.emit_init_context(cx, model, dict(fields, qacc=fields[prefix]))
        hessian = _solve_newton_iter.emit_hessian(cx, model, {**fields, **state})
        lower = cx.binary('copy', hessian)
        inverse, failed = _chol.emit_factor(cx, lower)
        factors.append((lower, inverse))
        grad = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
        cx.issue('sub', grad, grad, state['qfrc_constraint'])
        search = cx.binary('neg', grad)
        _chol.emit_solve(cx, lower, inverse, search)
        result = {key: state[key] for key in ('Ma', 'Jaref', 'active', 'efc_force', 'qfrc_constraint')}
        result.update(H=hessian, L=lower, failed=failed, grad=grad, search=search)
        outputs.update({f'{prefix}_{key}': tile for key, tile in result.items()})
    stale = cx.binary('neg', outputs['second_grad'])
    _chol.emit_solve(cx, *factors[0], stale)
    outputs['stale'] = stale
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def chain(mass, jac, weight, enabled, aref, smooth_force, smooth_acc, first, second):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, arg in enumerate((mass, jac, weight, enabled, aref, smooth_force, smooth_acc, first, second)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _solve_newton_iter.execute_ops(slots, ops)
        arrays = []
        for index in targets:
            array = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=array, src=slots[index])
            arrays.append(array)
        return tuple(arrays)

    kernel = _conv.Kernel('newton_active_factor_chain', tuple(fields), tuple(outputs), 1, cx.instructions,
                          cx.slot_bytes, chain, shapes[:len(fields)],
                          tuple(np.int32 if key == 'efc_active' else np.float32 for key in fields))
    return kernel, {key: tile.shape for key, tile in outputs.items()}


def _launch(probe, sizes, data):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    packed = _device.DeviceData(data.nenv, np.float32, {}, {}, {})
    batches = list(kernel.batches(data))
    for index, name in enumerate(kernel.reads):
        packed.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name, shape in sizes.items():
        dtype = np.int32 if name.endswith('_active') else np.float32
        packed.fields[name] = (shape if shape[1] > 1 else shape[:1], np.dtype(dtype))
        packed.tensors[name] = [None] * len(batches)
    launches = []
    _device._launch(probe, packed, kernel, launches)
    assert len(launches) == (data.nenv + 127) // 128
    assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in launches)
    actual = _testing.resident_view(probe, packed).read(*kernel.writes)
    assert all(np.isfinite(value).all() for value in actual.values())
    return actual, launches


def _check(mjm, source, slots, mass, point, mask, got, tols):
    jac = source.efc_J.reshape(-1, mjm.nv)
    residual = jac @ point - source.efc_aref
    assert np.all(abs(residual) > 16 * np.finfo(np.float32).eps)
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    active = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(active, [int(bit) for bit in mask])
    expected = np.zeros_like(got['active'])
    expected[slots] = active
    np.testing.assert_array_equal(got['active'], expected)
    assert got['failed'].item() == 0
    hessian = mass + jac.T @ np.diag(active * source.efc_D) @ jac
    ratios = {}

    def check(name, reference, segment, field):
        floor, tol = tols.lookup(segment, field, 'chip')
        ratios[name] = float(np.max(abs(got[name] - reference) / (abs(reference) + floor)) / tol)
        assert ratios[name] <= 1, (name, ratios[name])

    force = np.zeros(len(expected))
    force[slots] = source.efc_force
    jar = np.zeros(len(expected))
    jar[slots] = residual
    check('efc_force', force, KEY, 'efc_force')
    check('qfrc_constraint', source.qfrc_constraint, KEY, 'qfrc_constraint')
    check('Ma', mass @ point, KEY, 'qfrc_constraint')
    check('Jaref', jar, KEY, 'Jaref')
    for name, reference in (('Ma', mass.astype(np.float32) @ point), ('Jaref', jar), ('efc_force', force),
                            ('qfrc_constraint', source.qfrc_constraint)):
        np.testing.assert_array_equal(got[name], reference.astype(np.float32))
    check('L', np.linalg.cholesky(hessian), 'solve_m', 'solve_m_residual')
    np.testing.assert_array_equal(got['H'], np.tril(hessian).astype(np.float32))
    np.testing.assert_array_equal(np.triu(got['L'], 1), 0)
    fields = metrics.check_newton_direction(mjm, source, point, KEY, tols, 'chip',
                                            grad=got['grad'], search=got['search'])
    assert {field.field for field in fields} == {'newton:grad', 'newton:search'}
    for field in fields:
        assert field.ok, field.line()
        ratios[field.field] = field.err / field.tol
    system = got['H'].astype(np.float64) + np.tril(got['H'], -1).T
    search, grad = got['search'].astype(np.float64), got['grad'].astype(np.float64)
    bound = 16 * np.finfo(np.float32).eps * (abs(system) @ abs(search) + abs(grad) + 1)
    ratios['residual'] = float(np.max(abs(system @ search + grad) / bound))
    condition = float(np.linalg.cond(hessian, np.inf))
    reference = np.linalg.solve(hessian, source.qfrc_smooth + source.qfrc_constraint - mass @ point)
    forward = 16 * np.finfo(np.float32).eps * condition * (abs(reference) + 1)
    ratios['forward'] = float(np.max(abs(search - reference) / forward))
    assert max(ratios.values()) <= 1
    ratios['condition_inf'] = condition
    return ratios


def newton_active_factor_chain_measure():
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    source = mujoco.MjData(mjm)
    source.qpos[:] = .125
    source.qfrc_applied[:] = (.5, -1)
    mujoco.mj_forward(mjm, source)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    layout = layout_constraint.make_constraint_layout(model)
    slots = layout_constraint._destinations(mjm, source, model, layout)
    assert source.nefc == 3 and np.count_nonzero(source.efc_J.reshape(3, 2)[2]) == 2
    data = loader.put_data(mjm, [source], model, np.float32)
    points = np.array([[NEWTON_ACTIVE_FACTOR_CHAIN_POINTS[mask] for mask in case.split('-')]
                       for case in NEWTON_ACTIVE_FACTOR_CHAIN_CASES], np.float32)
    kernel, sizes = _newton_active_factor_chain_build(model)
    probe = Probe(kernel)
    launches = []
    for count in (len(NEWTON_ACTIVE_FACTOR_CHAIN_CASES), 1, 129):
        indices = (np.arange(count) + np.arange(count) // 128) % len(NEWTON_ACTIVE_FACTOR_CHAIN_CASES)
        shared = {key: np.repeat(getattr(data, key), count, axis=0) for key in kernel.reads[:-2]}
        inputs = SimpleNamespace(nenv=count, first=points[indices, 0], second=points[indices, 1], **shared)
        result, events = _launch(probe, sizes, inputs)
        launches.extend(events)
        if count == len(NEWTON_ACTIVE_FACTOR_CHAIN_CASES):
            actual = result
        else:
            for name, value in result.items():
                np.testing.assert_array_equal(value, actual[name][indices], err_msg=name)
    tols = metrics.Tolerances.load()
    @harness_path()
    def check_case(case):
        lane = NEWTON_ACTIVE_FACTOR_CHAIN_CASES.index(case)
        np.testing.assert_array_equal(actual['mass'][lane], mass.astype(np.float32))
        record = dict(case=case, mass=actual['mass'][lane].tolist())
        for prefix, mask, point in zip(('first', 'second'), case.split('-'), points[lane], strict=True):
            got = {key.removeprefix(prefix + '_'): value[lane] for key, value in actual.items()
                   if key.startswith(prefix + '_')}
            ratios = _check(mjm, source, slots, mass, point, mask, got, tols)
            record[prefix] = dict(qacc=point.tolist(), ratios=ratios,
                                  **{key: value.tolist() for key, value in got.items()})
        stale = actual['stale'][lane]
        old = actual['first_H'][lane].astype(np.float64)
        old += np.tril(old, -1).T
        grad = actual['second_grad'][lane].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (abs(old) @ abs(stale) + abs(grad) + 1)
        assert np.all(abs(old @ stale + grad) <= bound)
        rejected, = metrics.check_newton_direction(mjm, source, points[lane, 1], KEY, tols, 'chip', search=stale)
        assert rejected.field == 'newton:search' and not rejected.ok and rejected.err > rejected.tol
        record['stale'] = dict(search=stale.tolist(), error=rejected.err, tolerance=rejected.tol)
        return record

    report = dict(target='trn2', resources=probe.stats, launches=launches, slots=slots.tolist(),
                  efc_J=data.efc_J[0].tolist(), efc_D=data.efc_D[0].tolist(), efc_aref=data.efc_aref[0].tolist(),
                  qfrc_smooth=data.qfrc_smooth[0].tolist())
    return report, check_case


NEWTON_EQUAL_GRADIENT_CASES = ((1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (1, 4), (4, 1))
POINT = np.zeros(2, np.float32)
NEWTON_EQUAL_GRADIENT_XML = XML.replace('axis=".5', 'axis="-.5')


def _newton_equal_gradient_build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    cx = _conv.Context(1)
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    shapes = dict(M=(model.nC, 1), efc_J=(rows, 2), efc_D=(rows, 1), efc_active=(rows, 1),
                  efc_aref=(rows, 1), qfrc_smooth=(2, 1), qacc_smooth=(2, 1), qacc=(2, 1), other_D=(rows, 1))
    fields = {key: cx.temp(*shape, nl.int32 if key == 'efc_active' else nl.float32) for key, shape in shapes.items()}
    state = _solver.emit_init_context(cx, model, fields)
    mass = _newton_mass_base.emit_mass_base(cx, model, fields['M'])
    hessian = _solve_newton_iter.emit_hessian(cx, model, {**fields, **state})
    grad = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', grad, grad, state['qfrc_constraint'])
    outputs = {key: state[key] for key in ('Ma', 'Jaref', 'efc_force', 'qfrc_constraint')}
    outputs.update(row_active=state['active'], mass=mass, H=hessian, grad=grad)
    other = _solve_newton_iter.emit_hessian(cx, model, dict(fields, **state, efc_D=fields['other_D']))
    missing = cx.binary('copy', hessian)
    cx.issue('copy', missing.rows(1, 1).cols(0), mass.rows(1, 1).cols(0))
    outputs['missing_H'] = missing
    for name, matrix in [('search', hessian), ('stale', other), ('missing', missing)]:
        lower = cx.binary('copy', matrix)
        inverse, failed = _chol.emit_factor(cx, lower)
        direction = cx.binary('neg', grad)
        _chol.emit_solve(cx, lower, inverse, direction)
        outputs[name] = direction
        outputs['failed' if name == 'search' else name + '_failed'] = failed
        if name == 'search':
            outputs['L'] = lower
    slots_shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def kernel(raw, jac, weight, enabled, aref, force, smooth, point, previous):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(slots_shapes)]
        for index, arg in enumerate((raw, jac, weight, enabled, aref, force, smooth, point, previous)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _solve_newton_iter.execute_ops(slots, ops)
        arrays = []
        for index in targets:
            array = nl.ndarray(slots_shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=array, src=slots[index])
            arrays.append(array)
        return tuple(arrays)

    program = _conv.Kernel('equal_gradient', tuple(fields), tuple(outputs), 1, cx.instructions,
                           cx.slot_bytes, kernel, slots_shapes[:len(fields)],
                           tuple(np.int32 if key == 'efc_active' else np.float32 for key in fields))
    return program, {key: tile.shape for key, tile in outputs.items()}


def _snapshot(case, label):
    xml = (NEWTON_EQUAL_GRADIENT_XML if label == 'A'
           else NEWTON_EQUAL_GRADIENT_XML.replace('.5 .5 .001', '.25 .25 .001'))
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm).cast(np.float32)
    source = mujoco.MjData(mjm)
    source.qpos[:] = np.array(case) * (2 if label == 'A' else 3) / 32
    source.qfrc_applied[:] = (.5, -1)
    mujoco.mj_forward(mjm, source)
    mass = np.empty((2, 2))
    mujoco.mj_fullM(mjm, source, mass)
    slots = layout_constraint._destinations(mjm, source, model, layout_constraint.make_constraint_layout(model))
    assert source.nefc == 3 and np.count_nonzero(source.efc_J.reshape(3, 2)[2]) == 2
    data = loader.put_data(mjm, [source], model, np.float32)
    return SimpleNamespace(mjm=mjm, model=model, source=source, mass=mass, slots=slots, data=data)


def _inputs(program, pairs, indices, turn):
    ordered = [pairs[index][::(-1 if (index + turn) % 2 else 1)] for index in indices]
    fields = {key: np.concatenate([getattr(pair[0].data, key) for pair in ordered]) for key in program.reads[:-2]}
    return SimpleNamespace(nenv=len(indices), **fields, qacc=np.tile(POINT, (len(indices), 1)),
                           other_D=np.concatenate([pair[1].data.efc_D for pair in ordered]))


def newton_equal_gradient_measure():
    pairs = [[_snapshot(case, label) for label in 'AB'] for case in NEWTON_EQUAL_GRADIENT_CASES]
    program, sizes = _newton_equal_gradient_build(pairs[0][0].model)
    probe = Probe(program)
    launches, rounds = [], []
    for count in (len(NEWTON_EQUAL_GRADIENT_CASES), 1, 129):
        indices = (np.arange(count) + np.arange(count) // 128) % len(NEWTON_EQUAL_GRADIENT_CASES)
        for turn in range(3):
            result, events = _launch(probe, sizes, _inputs(program, pairs, indices, turn))
            launches.extend(dict(event, turn=turn, count=count) for event in events)
            if count == len(NEWTON_EQUAL_GRADIENT_CASES):
                rounds.append(result)
            if count != len(NEWTON_EQUAL_GRADIENT_CASES) or turn == 2:
                for name, value in result.items():
                    np.testing.assert_array_equal(value, rounds[turn % 2][name][indices], err_msg=name)
    return dict(target='trn2', launches=launches, resources=probe.stats), pairs, rounds


@harness_path()
def _check_case(index, pair, rounds):
    tols = metrics.Tolerances.load()
    order = 'BAB' if index % 2 else 'ABA'
    values = [{key: array[index] for key, array in result.items()} for result in rounds]
    first, second = values[:2]
    for key in ('grad', 'efc_force', 'qfrc_constraint', 'mass', 'row_active'):
        np.testing.assert_array_equal(first[key], second[key])
    assert np.all(first['grad'] != 0) and first['H'][1, 0] != second['H'][1, 0]
    directions = np.stack((first['search'], second['search'])).astype(np.float64)
    assert abs(np.linalg.det(directions)) > 16 * np.finfo(np.float32).eps * np.linalg.norm(directions, axis=1).prod()
    assert np.all(pair[0].source.efc_D != pair[1].source.efc_D)
    assert np.all(first['Jaref'][pair[0].slots] != second['Jaref'][pair[0].slots])
    record = dict(order=order, case=list(NEWTON_EQUAL_GRADIENT_CASES[index]), qacc=POINT.tolist(), snapshots=[])
    cache = {}
    for turn, label in enumerate(order):
        snap = pair['AB'.index(label)]
        got, other = values[turn], values[1 if turn == 0 else turn - 1]
        np.testing.assert_array_equal(got['mass'], snap.mass.astype(np.float32))
        ratios = _check(snap.mjm, snap.source, snap.slots, snap.mass, POINT, '111',
                        dict(got, active=got['row_active']), tols)
        jac = snap.source.efc_J.reshape(3, 2)
        terms = snap.source.efc_D[:, None, None] * jac[:, :, None] * jac[:, None, :]
        reference = np.tril(snap.mass + terms.sum(axis=0))
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(snap.mass) + abs(terms).sum(axis=0))
        ratios['curvature'] = float(np.max(abs(got['H'] - reference) / bound))
        assert ratios['curvature'] <= 1 and got['grad'] @ got['search'] < 0
        missing = reference.copy()
        missing[1, 0] = snap.mass[1, 0]
        np.testing.assert_array_equal(got['missing_H'], missing.astype(np.float32))
        assert np.any(abs(got['missing_H'] - reference) > bound)
        assert got['missing_failed'].item() == got['stale_failed'].item() == 0
        np.testing.assert_array_equal(got['stale'], other['search'])
        rejected = {}
        faults = dict(stale=got['stale'], missing=got['missing'])
        key = got['grad'].tobytes()
        if turn:
            faults['cached'] = cache[key]
        cache[key] = got['search']
        for fault, direction in faults.items():
            result, = metrics.check_newton_direction(snap.mjm, snap.source, POINT, KEY, tols, 'chip',
                                                     search=direction)
            assert result.field == 'newton:search' and not result.ok and result.err > result.tol, fault
            rejected[fault] = dict(error=result.err, tolerance=result.tol)
        record['snapshots'].append(dict(label=label, qpos=snap.source.qpos.tolist(), slots=snap.slots.tolist(),
                                        qfrc_smooth=snap.data.qfrc_smooth[0].tolist(),
                                        efc_D=snap.data.efc_D[0].tolist(), efc_J=snap.data.efc_J[0].tolist(),
                                        efc_aref=snap.data.efc_aref[0].tolist(), ratios=ratios, rejected=rejected,
                                        **{key: value.tolist() for key, value in got.items()}))
    return record
