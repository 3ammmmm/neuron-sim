"""Separate clipped force from quadratic curvature on Trainium."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common import reference as numpy_ref
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from tests.chip.solver.test_newton_mass_base import KEY, _launch
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

XML = '''<mujoco>
  <option solver="Newton" jacobian="dense" gravity="0 0 0"><flag island="disable"/></option>
  <worldbody><body>
    <joint type="slide" name="a" axis="1 0 0" frictionloss="1"
           solreffriction="-1 -1" solimpfriction=".5 .5 .001"/>
    <joint type="slide" name="b" axis=".5 .8660254037844386 0"/>
    <geom size=".1" mass="2" contype="0" conaffinity="0"/>
  </body></worldbody>
  <equality><joint joint1="a" joint2="b" solimp=".5 .5 .001"/></equality>
</mujoco>'''
POINT = np.array([.25, -.5], np.float32)
VELOCITY = {'inside': 0., 'negative': -1., 'positive': 1.}
PATH = ('inside', 'negative', 'positive', 'inside')
BOUND = 16 * float(np.finfo(np.float32).eps)


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.newton import newton_eq_friction_block as _newton_eq_friction_block
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as _newton_equality_curvature
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    cx = _conv.Context(1)
    fields = {name: cx.temp(rows, cols, nl.int32 if name == 'efc_active' else nl.float32)
              for name, (rows, cols) in dict(M=(model.nC, 1), efc_J=(2, 2), efc_D=(2, 1), efc_active=(2, 1),
                                              efc_frictionloss=(2, 1), efc_aref=(2, 1), qacc=(2, 1),
                                              qfrc_smooth=(2, 1), qacc_smooth=(2, 1)).items()}
    state = _solver.emit_init_context(cx, model, fields)
    outputs = {key: state[key] for key in ('Ma', 'Jaref', 'efc_force', 'qfrc_constraint')}
    outputs['row_active'] = state['active']
    jac = fields['efc_J']
    base = cx.binary('sub', state['Ma'], fields['qfrc_smooth'])
    grad = cx.binary('sub', base, state['qfrc_constraint'])
    eq_force = _matvec.emit_jtf(cx, jac.rows(0, 1), state['efc_force'].rows(0, 1))
    dropped = cx.binary('sub', base, eq_force)
    outputs.update(grad=grad, dropped_grad=dropped)
    for prefix, mask in (('', state['active']), ('stale_', fields['efc_active'])):
        matrix = _newton_eq_friction_block.emit(cx, model, fields['M'], jac, fields['efc_D'], mask)
        outputs[prefix + 'H'] = matrix
        outputs[prefix + 'search'] = _newton_direction.emit(cx, cx.binary('copy', matrix), cx.binary('copy', grad))
    outputs['dropped_search'] = _newton_direction.emit(cx, cx.binary('copy', outputs['H']), cx.binary('copy', dropped))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] += len(fields) + len(outputs)

    @nki.jit
    def chain(mass, jacobian, weight, enabled, loss, aref, point, smooth, acc):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for index, arg in enumerate((mass, jacobian, weight, enabled, loss, aref, point, smooth, acc)):
            nisa.dma_copy(dst=slots[index], src=arg)
        _newton_equality_curvature.execute_ops(slots, ops, solve_newton.execute_ops)
        results = []
        for index in targets:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    kernel = _conv.Kernel('newton_saturated_gradient', tuple(fields), tuple(outputs), 1, cx.instructions,
                          cx.slot_bytes, chain, shapes[:len(fields)],
                          tuple(np.int32 if key == 'efc_active' else np.float32 for key in fields))
    return Probe(kernel), {name: tile.shape for name, tile in outputs.items()}


def _reference(mjm, model, name):
    source = mujoco.MjData(mjm)
    source.qvel[:] = VELOCITY[name]
    source.qfrc_applied[:] = (.5, -1.)
    mujoco.mj_forward(mjm, source)
    jac = source.efc_J.reshape(2, 2)
    residual = jac @ POINT - source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    active = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(active, [True, name == 'inside'])
    assert residual[0] != 0 and source.efc_force[1] != 0
    if name != 'inside':
        assert residual[1] * VELOCITY[name] > source.efc_frictionloss[1] / source.efc_D[1]
    mass = np.empty((2, 2))
    mujoco.mj_fullM(mjm, source, mass)
    assert mass[0, 1] != 0 and jac[0] @ jac[1] != 0
    matrix = mass + jac.T @ np.diag(source.efc_D * active) @ jac
    grad = mass @ POINT - source.qfrc_smooth - source.qfrc_constraint
    data = loader.put_data(mjm, [source], model, np.float32)
    ctx = numpy_ref.init_context(model, data, POINT[None])
    inertia = mass_base(model, data)
    block = equality_curvature(inertia, data.efc_J[:, :1], data.efc_D[:, :1], ctx.active[:, :1])
    block += (ctx.active[:, 1] * data.efc_D[:, 1])[:, None, None] * np.outer(jac[1], jac[1])
    np.testing.assert_array_equal(inertia[0], mass.astype(np.float32))
    np.testing.assert_array_equal(ctx.active[0], active)
    np.testing.assert_array_equal(ctx.efc_force[0], source.efc_force.astype(np.float32))
    np.testing.assert_array_equal(block[0], matrix.astype(np.float32))
    reference_grad = ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint
    np.testing.assert_array_equal(reference_grad[0], grad.astype(np.float32))
    reference = dict(Ma=mass @ POINT, Jaref=residual, efc_force=source.efc_force.copy(), row_active=active,
                     qfrc_constraint=source.qfrc_constraint.copy(), H=matrix, grad=grad)
    return source, reference, newton_direction(block, reference_grad)[0]


def _ratio(value, expected):
    return float(np.max(abs(value - expected) / (BOUND * (1 + abs(expected)))))


def _score(mjm, source, reference, direction, got, table, checks):
    np.testing.assert_array_equal(got['row_active'], reference['row_active'])
    ratios = {key: _ratio(got[key], expected) for key, expected in reference.items() if key != 'row_active'}
    matrix, search, grad = (got[key].astype(float) for key in ('H', 'search', 'grad'))
    scale = 1 + abs(matrix) @ abs(search) + abs(grad)
    ratios['backward'] = float(np.max(abs(matrix @ search + grad) / (BOUND * scale)))
    condition = float(np.linalg.cond(reference['H'], np.inf))
    solution = np.linalg.solve(reference['H'], -reference['grad'])
    ratios['forward'] = _ratio(search, solution) / condition
    ratios['vs_reference'] = _ratio(search, direction.astype(float)) / condition
    assert np.dot(grad, search) < 0

    def check(**fields):
        return metrics.check_newton_direction(mjm, source, POINT, KEY, table, 'chip', **fields)

    for item in checks:
        ratios[item.field] = item.err / item.tol
    reference_check, = check(search=direction)
    assert reference_check.ok, reference_check.line()
    ratios['reference_search'] = reference_check.err / reference_check.tol
    assert max(ratios.values()) <= 1, ratios
    rejected = {}
    if not reference['row_active'][1]:
        assert _ratio(got['stale_H'], reference['H']) > 1
        for key in ('stale_search', 'dropped_grad', 'dropped_search'):
            wrong, = check(**{key.split('_')[1]: got[key]})
            assert not wrong.ok and wrong.err > wrong.tol, wrong.line()
            rejected[key] = dict(error=wrong.err, tolerance=wrong.tol)
    return dict(outputs={key: value.tolist() for key, value in got.items()}, condition_inf=condition,
                error_over_bound=ratios, rejected=rejected)


@harness_path()
def measure():
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    refs = {name: _reference(mjm, model, name) for name in VELOCITY}
    probe, sizes = _build(model)
    table = metrics.Tolerances.load()
    samples, runs = {}, []
    for count in (1, 7, 129):
        for step in range(len(PATH)):
            lanes = [PATH[step] if index % 2 == 0 else PATH[-1 - step] for index in range(count)]
            data = loader.put_data(mjm, [refs[name][0] for name in lanes], model, np.float32)
            data.qacc[:] = POINT
            actual, launches = _launch(probe, sizes, data)
            assert [event['nenv'] for event in launches] == ([count] if count <= 128 else [128, 1])
            for index, name in enumerate(lanes):
                got = {key: value[index] for key, value in actual.items()}
                inputs = {key: getattr(data, key)[index].tolist() for key in probe.kernel.reads}
                checks = metrics.check_newton_direction(mjm, refs[name][0], POINT, KEY, table, 'chip',
                                                         grad=got['grad'], search=got['search'])
                assert {item.field for item in checks} == {'newton:grad', 'newton:search'}
                assert all(item.ok for item in checks), [item.line() for item in checks]
                if name not in samples:
                    samples[name] = _score(mjm, *refs[name], got, table, checks)
                    samples[name]['inputs'] = inputs
                else:
                    assert inputs == samples[name]['inputs']
                    assert {key: value.tolist() for key, value in got.items()} == samples[name]['outputs']
            runs.append(dict(nenv=count, step=step, even=lanes[0], odd=lanes[1] if count > 1 else None,
                             launches=launches))
    return dict(target='trn2', core=0, resources=probe.stats, samples=samples, runs=runs)


def test_block():
    """Clipped friction force and quadratic equality curvature on the chip, for 1, 7 and 129 rows."""
    result = measure()
    assert [run['nenv'] for run in result['runs']] == [count for count in (1, 7, 129) for _ in PATH]
    assert set(result['samples']) == set(VELOCITY)
