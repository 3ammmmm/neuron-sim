"""Trainium: two independent elliptic blocks sharing a Newton solve."""

from contextlib import contextmanager
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.solver.newton_directions import test_cone_newton_direction as gate

pytestmark = pytest.mark.chip

BRANCHES = {
    'both': ['cone', 'cone'], 'first': ['cone', 'satisfied'], 'second': ['satisfied', 'cone'],
    'swapped': ['cone', 'cone'], 'quadratic': ['cone', 'quadratic'],
    'satisfied': ['satisfied', 'satisfied'], 'masked': ['masked', 'masked'],
}
MODES = tuple(BRANCHES)
FAULTS = ('omit_second', 'mixed_tangents')
READS = ('M', 'qacc', 'smooth', 'jac', 'force', 'active', 'diag', 'jar', 'fri')
WRITES = ('base', 'block0', 'block1', 'H', 'grad', 'search')


def build(model, fault='clean'):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_cone_curvature as _newton_cone_curvature
    from neuron_sim.solver.newton import newton_trial_gradient as _newton_trial_gradient
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton_directions import newton_cone_next_direction as _newton_cone_next_direction
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    cx = _conv.Context(1)
    nv = model.nv
    mass, point, smooth = cx.temp(model.nC, 1), cx.temp(nv, 1), cx.temp(nv, 1)
    jac, force = cx.temp(6, nv), cx.temp(6, 1)
    active = cx.temp(6, 1, nl.int32)
    diag, jar, fri = (cx.temp(6, 1) for _ in range(3))
    base = _newton_mass_base.emit_mass_base(cx, model, mass)
    matrix = cx.binary('copy', base)
    blocks = []
    if fault == 'mixed_tangents':
        cx.issue('copy', jar.rows(4, 2), jar.rows(1, 2))
    for offset in (0, 3):
        inputs = [tile.rows(offset, 3) for tile in (active, diag, jar, fri, jac)]
        block = _newton_cone_curvature.emit(cx, *inputs)
        blocks.append(block)
        if offset == 0 or fault != 'omit_second':
            cx.issue('add', matrix, matrix, block)
    inertia, constraint, grad = _newton_trial_gradient.emit(cx, model, mass, point, smooth, jac, force)
    cx.release(inertia)
    cx.release(constraint)
    search = _newton_direction.emit(cx, cx.binary('copy', matrix), cx.binary('copy', grad))
    outputs = tuple(tile.slot for tile in (base, *blocks, matrix, grad, search))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(READS) + len(outputs)

    @nki.jit
    def kernel(mass, point, smooth, jac, force, active, diag, jar, fri):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((mass, point, smooth, jac, force, active, diag, jar, fri)):
            nisa.dma_copy(dst=slots[index], src=value)
        _newton_cone_next_direction.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            result.append(dest)
        return tuple(result)

    return _conv.Kernel('newton_two_cones_' + fault, READS, WRITES, 1, cx.instructions, cx.peak, kernel,
                        shapes[:len(READS)], types[:len(READS)])


def sample(mjm, mode, variant=0):
    case = gate._case(mjm, 0)
    first, second = case.jac.reshape(2, 3, -1)
    assert np.any(first.any(axis=0) & second.any(axis=0))
    assert np.linalg.matrix_rank(np.vstack((first[1:], second[1:]))) > 2
    case.jar[:, 1] += variant / 64
    if mode in ('second', 'satisfied', 'masked'):
        case.jar[0, 0] = 4
    if mode in ('first', 'satisfied', 'masked'):
        case.jar[1, 0] = 4
    if mode == 'quadratic':
        case.jar[1, 0] = -4
    data = case.data
    data.efc_aref[:] = case.jac @ case.qacc - case.jar.ravel()
    mujoco.mj_constraintUpdate(mjm, data, case.jar.ravel(), None)
    case.force = data.efc_force.copy()
    case.states = data.efc_state.reshape(2, 3).copy()
    if mode == 'masked':
        case.active[:] = 0
        case.jar[:, 0] = 0
    if mode == 'swapped':
        for name in ('jac', 'force', 'active', 'diag', 'jar', 'fri', 'states'):
            setattr(case, name, np.roll(getattr(case, name), len(getattr(case, name)) // 2, axis=0))
    return case


def reference(mjm, case):
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, case.data, mass)
    assert mass[0, 1] != 0 and np.linalg.eigvalsh(mass).min() > 0
    grad = mass @ case.qacc - case.smooth
    blocks, branches = [], []
    for group, rows in enumerate(case.jac.reshape(2, 3, -1)):
        normal, *tangent = case.jar[group]
        mu, *friction = case.fri[group]
        scaled = np.array(friction) * tangent
        radius = np.linalg.norm(scaled)
        weights = case.diag.reshape(2, 3)[group]
        live = case.active[3 * group]
        if not live or normal >= radius:
            branch = 'satisfied' if live else 'masked'
            block = np.zeros_like(mass)
            state = mujoco.mjtConstraintState.mjCNSTRSTATE_SATISFIED
        elif radius + mu**2 * normal <= 0:
            branch = 'quadratic'
            block = rows.T @ (weights[:, None] * rows)
            grad += rows.T @ (weights * case.jar[group])
            state = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        else:
            branch = 'cone'
            axes = np.diag(friction) @ rows[1:]
            unit = scaled / radius
            radial = unit @ axes - rows[0]
            transverse = np.array([-unit[1], unit[0]]) @ axes
            weight = weights[0] / (1 + mu**2)
            gap = radius - normal
            grad += weight * gap * radial
            block = weight * (np.outer(radial, radial) + gap / radius * np.outer(transverse, transverse))
            state = mujoco.mjtConstraintState.mjCNSTRSTATE_CONE
        np.testing.assert_array_equal(case.states[group], int(state))
        blocks.append(block)
        branches.append(branch)
    matrix = mass + blocks[0] + blocks[1]
    return branches, dict(base=mass, block0=blocks[0], block1=blocks[1], H=matrix, grad=grad,
                          search=np.linalg.solve(matrix, -grad))


def launch(model, program, cases):
    from neuron_sim.runtime import device as _device

    count = len(cases)
    fields = {name: np.stack([getattr(case, name) for case in cases]) for name in READS}
    batches = list(program.batches(SimpleNamespace(nenv=count, **fields)))
    packed = _device.DeviceData(count, np.float32, {}, {}, {})
    for index, name in enumerate(READS):
        packed.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name in WRITES:
        width = 1 if name in ('grad', 'search') else model.nv
        packed.fields[name] = ((1, model.nv, width), np.dtype(np.float32))
        packed.tensors[name] = [None] * len(batches)
    launches = []
    _device._launch(model, packed, program, launches)
    assert [item['executed'] for item in launches] == ['chip'] * ((count + 127) // 128)
    assert sum(item['nenv'] for item in launches) == count
    outputs = {}
    for name in WRITES:
        values = _device.read_field(packed, name)[:, 0]
        assert np.isfinite(values).all() and values.dtype == np.float32
        outputs[name] = values.squeeze(-1) if values.shape[-1] == 1 else values
    return launches, [{name: values[index] for name, values in outputs.items()} for index in range(count)]


def measure(context, case, actual):
    branches, expected = reference(context.mjm, case)
    np.testing.assert_array_equal(actual['base'], expected['base'])
    ratios = {}
    for name in ('block0', 'block1', 'H'):
        target = expected[name]
        if not target.any():
            np.testing.assert_array_equal(actual[name], 0.)
        ratios[name] = float(np.max(abs(actual[name] - target) / (gate.BOUND * (1 + abs(target)))))
    checks = context.metrics.check_newton_direction(context.mjm, case.data, case.qacc, gate.KEY, context.tols,
                                                     'kernel', search=actual['search'], grad=actual['grad'])
    for check in checks:
        name = check.field.removeprefix('newton:')
        ratios[check.field] = check.err / check.tol
        target = expected[name]
        ratios[name] = float(np.max(abs(actual[name] - target) / (check.tol * (check.floor + abs(target)))))
    assert {check.field for check in checks} == {'newton:grad', 'newton:search'}
    matrix, grad, search = (actual[name].astype(np.float64) for name in ('H', 'grad', 'search'))
    scale = abs(matrix) @ abs(search) + abs(grad) + 1
    ratios['residual'] = float(np.max(abs(matrix @ search + grad) / (gate.BOUND * scale)))
    return dict(branches=branches, ratios=ratios, checks_ok=all(check.ok for check in checks),
                chip={name: value.tolist() for name, value in actual.items()})


def validate(record):
    for name, ratio in record['ratios'].items():
        assert ratio <= 1, f'{name} mismatch: {ratio}'
    assert record['checks_ok']


@contextmanager
def environment():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        mjm = mujoco.MjModel.from_xml_string(gate.XML)
        model = loader.put_model(mjm).cast(np.float32)
        yield SimpleNamespace(mjm=mjm, model=model, metrics=metrics, tols=metrics.Tolerances.load())


@pytest.fixture(scope='module')
def context():
    with environment() as current:
        yield current


def replay(context, count, fault='clean'):
    program = build(context.model, fault)
    cases = [sample(context.mjm, MODES[index % len(MODES)], index // len(MODES)) for index in range(count)]
    launches, outputs = launch(context.model, program, cases)
    records = [measure(context, case, actual) for case, actual in zip(cases, outputs, strict=True)]
    for index, record in enumerate(records):
        mode = MODES[index % len(MODES)]
        assert record['branches'] == BRANCHES[mode]
        record['mode'] = mode
    return dict(launches=launches, records=records)


@pytest.fixture(scope='module')
def samples(context):
    return dict(zip(MODES, replay(context, len(MODES))['records'], strict=True))


@pytest.mark.parametrize('mode', MODES)
def test_two_cones(samples, mode):
    validate(samples[mode])


def test_superposition(samples):
    both, first, second, swapped = (samples[key]['chip'] for key in MODES[:4])
    for index, single in enumerate((first, second)):
        block = both[f'block{index}']
        assert np.count_nonzero(block) > 4
        np.testing.assert_array_equal(block, single[f'block{index}'])
        np.testing.assert_array_equal(block, swapped[f'block{1-index}'])
        np.testing.assert_array_equal(single[f'block{1-index}'], 0.)
    for name in ('H', 'grad'):
        terms = np.array([first[name], second[name], samples['satisfied']['chip'][name]])
        bound = gate.BOUND * (1 + abs(terms).sum(axis=0))
        assert np.all(abs(both[name] - (terms[0] + terms[1] - terms[2])) <= bound)
        assert np.all(abs(np.subtract(both[name], swapped[name])) <= bound)


@pytest.mark.parametrize('count', [1, 129])
def test_batch(context, count):
    for record in replay(context, count)['records']:
        validate(record)


def reject(record, fault):
    field = 'H' if fault == 'omit_second' else 'block1'
    with pytest.raises(AssertionError, match=f'{field} mismatch'):
        validate(record)
    assert record['ratios']['newton:search'] > 1 and not record['checks_ok']
    assert record['ratios']['newton:grad'] <= 1


@pytest.mark.parametrize('fault', FAULTS)
def test_rejects_fault(context, fault):
    reject(replay(context, 1, fault)['records'][0], fault)


def report(context):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    result = _testing.instruction_report(build(context.model))
    result.update(device='trn2', core=_device._CORE, dtype='float32', modes=MODES,
                  ratios='max error / bound; newton:* via check_newton_direction at solve_newton@validation/kernel',
                  clean=replay(context, len(MODES)), faults={})
    for record in result['clean']['records']:
        validate(record)
    result['batches'] = []
    for count in (1, 129):
        run = replay(context, count)
        records = run['records']
        for record in records:
            validate(record)
        peaks = {key: max(record['ratios'][key] for record in records) for key in records[0]['ratios']}
        result['batches'].append(dict(nenv=count, launches=run['launches'], peak_ratios=peaks))
    for fault in FAULTS:
        run = replay(context, 1, fault)
        reject(run['records'][0], fault)
        result['faults'][fault] = run
    return result
