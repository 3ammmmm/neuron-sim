"""Refresh one tendon friction Hessian across three resident trial points."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.chip.solver.test_newton_mass_base import _launch
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

KEY = 'solve_newton@training'
BOUND = 16 * float(np.finfo(np.float32).eps)
XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <worldbody><body>
    <joint name="a" type="slide" axis="1 0 0"/>
    <joint name="b" type="slide" axis=".5 .8660254037844386 0"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  <tendon><fixed frictionloss="1" solimpfriction=".5 .5 .001">
    <joint joint="a" coef="2"/><joint joint="b" coef="-1"/>
  </fixed></tendon>
</mujoco>'''
CASES = {
    'positive-interior-negative': (6, 1, -6),
    'positive-steady': (7, 8, 6),
    'negative-interior-positive': (-8, -2, 7),
    'interior-steady': (3, -1, 2),
    'positive-zero-negative': (8, 0, -7),
    'negative-steady': (-6, -8, -7),
    'interior-positive-interior': (-3, 6, 4),
    'interior-negative-interior': (2, -7, -4),
}
STAGES = ('first', 'middle', 'last')


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    from neuron_sim.solver.newton.newton_friction_curvature import kernel as _newton_friction_curvature
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    cx = _conv.Context(1)
    sizes = dict(M=(model.nC, 1), efc_J=(1, 2), efc_D=(1, 1), efc_active=(1, 1), efc_frictionloss=(1, 1),
                 efc_aref=(1, 1), qfrc_smooth=(2, 1), qacc_smooth=(2, 1))
    sizes.update(dict.fromkeys(STAGES, (2, 1)))
    fields = {key: cx.temp(*size, nl.int32 if key == 'efc_active' else nl.float32) for key, size in sizes.items()}
    mass = _newton_mass_base.emit_mass_base(cx, model, fields['M'])
    outputs = {'mass': mass}
    previous = None
    for stage in STAGES:
        state = _solver.emit_init_context(cx, model, dict(fields, qacc=fields[stage]))
        curvature = _newton_friction_curvature.emit(cx, fields['efc_J'], fields['efc_D'], state['active'])
        grad = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
        cx.issue('sub', grad, grad, state['qfrc_constraint'])
        hessian = cx.binary('add', mass, curvature)
        search = _newton_direction.emit(cx, cx.binary('copy', hessian), cx.binary('copy', grad))
        result = {name: state[name] for name in ('Jaref', 'active', 'efc_force', 'qfrc_constraint', 'Ma')}
        result.update(curvature=curvature, H=hessian, grad=grad, search=search)
        if previous is not None:
            result['stale'] = _newton_direction.emit(cx, cx.binary('add', mass, previous), cx.binary('copy', grad))
        outputs.update({f'{stage}_{key}': value for key, value in result.items()})
        previous = curvature

    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def chain(matrix, jac, weight, enabled, loss, aref, force, smooth, first, middle, last):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        inputs = (matrix, jac, weight, enabled, loss, aref, force, smooth, first, middle, last)
        for index, arg in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=arg)
        _newton_friction_curvature.execute_ops(slots, ops, _solve_newton_iter.execute_ops)
        arrays = []
        for index in targets:
            array = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=array, src=slots[index])
            arrays.append(array)
        return tuple(arrays)

    kernel = _conv.Kernel('friction_curvature', tuple(fields), tuple(outputs), 1, cx.instructions,
                          cx.slot_bytes, chain, shapes[:len(fields)],
                          tuple(np.int32 if key == 'efc_active' else np.float32 for key in fields))
    return kernel, {key: tile.shape for key, tile in outputs.items()}


def _residual(matrix, search, grad):
    matrix, search, grad = (value.astype(np.float64) for value in (matrix, search, grad))
    scale = abs(matrix) @ abs(search) + abs(grad) + 1
    return float(np.max(abs(matrix @ search + grad) / (BOUND * scale)))


@harness_path()
def _check(mjm, source, mass, point, target, got, previous, tols):
    jac = source.efc_J.reshape(1, 2)
    residual = jac @ point - source.efc_aref
    assert residual.item() == target
    weight, loss = source.efc_D.item(), source.efc_frictionloss.item()
    threshold = loss / weight
    assert abs(abs(target) - threshold) > BOUND * (threshold + 1)
    inside = abs(target) < threshold
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    assert (source.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC) == inside
    assert got['active'].item() == int(inside)
    force = -np.clip(weight * residual, -loss, loss)
    constraint = jac.T @ force
    curvature = weight * (jac.T @ jac) if inside else np.zeros_like(mass)
    hessian = mass + curvature
    grad = mass @ point - source.qfrc_smooth - constraint
    reference = np.linalg.solve(hessian, -grad)
    ratios = {}
    for name, expected in (('Jaref', residual), ('efc_force', force), ('qfrc_constraint', constraint),
                           ('Ma', mass @ point)):
        floor, tol = tols.lookup(KEY, 'qfrc_constraint' if name == 'Ma' else name, 'chip')
        ratios[name] = float(np.max(abs(got[name] - expected) / (abs(expected) + floor)) / tol)
    for name, expected in (('curvature', curvature), ('H', hessian), ('grad', grad)):
        ratios[name] = float(np.max(abs(got[name] - expected) / (BOUND * (abs(expected) + 1))))
    np.testing.assert_array_equal(got['curvature'], curvature.astype(np.float32))
    np.testing.assert_array_equal(got['H'], mass.astype(np.float32) + got['curvature'])
    fields = metrics.check_newton_direction(mjm, source, point, KEY, tols, 'chip',
                                            search=got['search'], grad=got['grad'])
    assert {field.field for field in fields} == {'newton:grad', 'newton:search'}
    for field in fields:
        assert field.ok, field.line()
        ratios[field.field] = field.err / field.tol
    condition = float(np.linalg.cond(hessian, np.inf))
    ratios['residual'] = _residual(got['H'], got['search'], got['grad'])
    ratios['forward'] = float(np.max(abs(got['search'] - reference) / (BOUND * condition * (abs(reference) + 1))))
    record = dict(qacc=point.tolist(), condition_inf=condition, ratios=ratios,
                  **{name: value.tolist() for name, value in got.items()})
    if previous is not None:
        changed = previous['active'].item() != int(inside)
        ratios['old_system'] = _residual(previous['H'], got['stale'], got['grad'])
        stale, = metrics.check_newton_direction(mjm, source, point, KEY, tols, 'chip', search=got['stale'])
        assert stale.field == 'newton:search' and np.isfinite(stale.err)
        assert stale.ok == (not changed), stale.line()
        if not changed:
            np.testing.assert_array_equal(got['search'], got['stale'])
        record.update(stale_rejected=not stale.ok, stale_ratio=stale.err / stale.tol)
    assert max(ratios.values()) <= 1, ratios
    return record


def measure():
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = (.5, -1)
    mujoco.mj_forward(mjm, source)
    assert source.nefc == source.nf == 1 and source.efc_id.item() == 0
    assert source.efc_type.item() == mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON
    mass = np.empty((2, 2))
    mujoco.mj_fullM(mjm, source, mass)
    assert mass[0, 1] != 0 and np.count_nonzero(source.efc_J) == 2
    data = loader.put_data(mjm, [source], model, np.float32)
    assert data.efc_active.item()
    points = np.zeros((len(CASES), 3, 2), np.float32)
    points[:, :, 0] = np.array(list(CASES.values())) / source.efc_J[0]
    kernel, sizes = _build(model)
    probe = Probe(kernel)
    shared = {key: getattr(data, key) for key in kernel.reads if key not in STAGES}
    launches = []
    for count in (len(CASES), 1, 129):
        lanes = (np.arange(count) + np.arange(count) // 128) % len(CASES)
        inputs = {key: np.repeat(value, count, axis=0) for key, value in shared.items()}
        inputs.update({stage: points[lanes, index] for index, stage in enumerate(STAGES)})
        result, events = _launch(probe, sizes, SimpleNamespace(nenv=count, **inputs))
        launches.extend(events)
        if count == len(CASES):
            actual = result
        else:
            for name, value in result.items():
                np.testing.assert_array_equal(value, actual[name][lanes], err_msg=name)
    tols = metrics.Tolerances.load()

    def check_case(case):
        lane = tuple(CASES).index(case)
        np.testing.assert_array_equal(actual['mass'][lane], mass.astype(np.float32))
        previous = None
        frames = {}
        for stage, point, target in zip(STAGES, points[lane], CASES[case], strict=True):
            got = {key.removeprefix(stage + '_'): value[lane] for key, value in actual.items()
                   if key.startswith(stage + '_')}
            frames[stage] = _check(mjm, source, mass, point, target, got, previous, tols)
            previous = got
        mask = [frames[stage]['active'][0] for stage in STAGES]
        if case.endswith('steady'):
            assert mask == [int(case == 'interior-steady')] * 3
        else:
            assert mask == ([1, 0, 1] if case.startswith('interior') else [0, 1, 0])
        return frames

    report = dict(target='trn2', resources=probe.stats, launches=launches, mass=actual['mass'][0].tolist(),
                  inputs={key: value[0].tolist() for key, value in shared.items()})
    return report, check_case


@pytest.fixture(scope='module')
def measured():
    return measure()


@pytest.mark.parametrize('case', CASES)
def test_case(measured, case):
    """One tendon friction Hessian refreshed at three trial points, each within the bound of the C reference."""
    _report, check_case = measured
    frames = check_case(case)
    assert set(frames) == set(STAGES)
