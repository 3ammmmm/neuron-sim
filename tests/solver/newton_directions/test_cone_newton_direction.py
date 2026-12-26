"""Two elliptic contacts at one Newton point, from raw inertia to the factored solve."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program

BOUND = 16 * float(np.finfo(np.float32).eps)
KEY = 'solve_newton@validation'
XML = '''<mujoco>
  <option solver="Newton" cone="elliptic" jacobian="dense" gravity="0 0 0">
    <flag island="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body><joint type="slide" axis="0 0 1"/><geom size=".1" mass="2" contype="0" conaffinity="0"/>
      <body><joint type="slide" axis="0 0 1"/>
        <geom name="left" pos="-.4 0 .08" size=".1" mass=".5"/>
        <geom name="right" pos=".4 0 .08" size=".1" mass=".5"/>
      </body>
    </body>
    <body><joint type="slide"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
    <body><joint type="slide"/><geom size=".1" mass="1" contype="0" conaffinity="0"/></body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="left" friction=".5 1.25 .1 .1 .1"/>
    <pair geom1="floor" geom2="right" friction="1 .375 .1 .1 .1"/>
  </contact>
</mujoco>'''


def _build(model):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import (
        newton_cone_curvature as _newton_cone_curvature,
        newton_trial_gradient as _newton_trial_gradient,
    )
    from neuron_sim.solver.newton_directions import newton_cone_next_direction as _newton_cone_next_direction
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base

    cx = _conv.Context(1)
    nv = model.nv
    inputs = ('M', 'qacc', 'smooth', 'jac', 'force', 'active', 'diag', 'jar', 'fri')
    mass, point, smooth = cx.temp(model.nC, 1), cx.temp(nv, 1), cx.temp(nv, 1)
    jac, force = cx.temp(6, nv), cx.temp(6, 1)
    active = cx.temp(6, 1, nl.int32)
    diag, jar, fri = (cx.temp(6, 1) for _ in range(3))
    hessian = _newton_mass_base.emit_mass_base(cx, model, mass)
    for start in (0, 3):
        block = _newton_cone_curvature.emit(cx, *(tile.rows(start, 3) for tile in (active, diag, jar, fri, jac)))
        cx.issue('add', hessian, hessian, block)
        cx.release(block)
    inertia, constraint, grad = _newton_trial_gradient.emit(cx, model, mass, point, smooth, jac, force)
    cx.release(inertia)
    cx.release(constraint)
    lower = cx.binary('copy', hessian)
    search = _newton_direction.emit(cx, lower, cx.binary('copy', grad))
    outputs = tuple(tile.slot for tile in (hessian, lower, grad, search))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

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

    return _conv.Kernel('cone_direction', inputs, ('H', 'lower', 'grad', 'search'), 1, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types[:len(inputs)])


def _case(mjm, lane):
    data = mujoco.MjData(mjm)
    mode = lane % 7
    if mode == 6:
        data.qpos[0] = 1
    mujoco.mj_forward(mjm, data)
    order = (4, 2, 3)[lane % 3]
    point = np.array([.25, -.5, .125, .375])
    point[order:] = 0
    data.qfrc_smooth[:] = [.5, -.25, .375, -.125]
    data.qfrc_smooth[order:] = 0
    jac = np.array([[1, .25, 0, .5], [.5, -1, .25, 0], [0, .75, -.5, .25],
                    [-.25, 1, .5, 0], [.75, .25, 0, -.5], [-.5, .5, .25, 1]])
    jac[:, order:] = 0
    jar = np.array([[.25, 1., -.75], [-.125, .75, 1.]])
    for group, rows in enumerate(jac.reshape(2, 3, 4)):
        angle = (lane * (1 + group) % 13) * np.pi / 8
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        rows[1:] = rotation @ rows[1:]
        jar[group, 1:] = rotation @ jar[group, 1:]
    if mode in (1, 3):
        jar[0, 0] = 4
    if mode in (2, 3):
        jar[1, 0] = 4
    if mode == 4:
        jar[1, 0] = -4
    if mode == 5:
        jar[0] = 0
    diag = np.array([2, 2, .32, 1.5, 1.5, 1.5 / .375**2])
    if mode == 6:
        assert data.nefc == data.ncon == 0
        fri = np.ones((2, 3))
        force = np.zeros(6)
    else:
        assert data.nefc == 6 and list(data.contact.efc_address) == [0, 3]
        data.efc_J[:] = jac.ravel()
        data.efc_D[:] = diag
        data.efc_R[:] = 1 / diag
        data.efc_aref[:] = jac @ point - jar.ravel()
        mujoco.mj_constraintUpdate(mjm, data, jar.ravel(), None)
        fri = np.column_stack((data.contact.mu, data.contact.friction[:, :2]))
        force = data.efc_force
    return SimpleNamespace(data=data, order=order, M=data.M, qacc=point, smooth=data.qfrc_smooth, jac=jac,
                           force=force, active=np.full(6, mode != 6, np.int32), diag=diag, jar=jar, fri=fri)


def _dense(mjm, case, fault=None):
    mass = np.empty((4, 4))
    mujoco.mj_fullM(mjm, case.data, mass)
    hessian = mass.copy()
    grad = mass @ case.qacc - case.smooth
    for group in range(case.data.ncon):
        rows = case.jac[3 * group:3 * group + 3]
        normal, *tangent = case.jar[group]
        mu = case.fri[group, 0]
        scale = case.fri[0 if fault == 'stale' else group, 1:]
        scaled = scale * tangent
        radius = np.linalg.norm(scaled)
        if normal >= radius:
            continue
        diag = case.diag.reshape(2, 3)[group]
        if mu**2 * normal + radius <= 0:
            block = np.diag(diag)
            slope = diag * case.jar[group]
        else:
            unit = scaled / radius
            gap = radius - normal
            weight = diag[0] / (1 + mu**2)
            derivative = np.r_[-1., scale * unit]
            slope = weight * gap * derivative
            block = weight * np.outer(derivative, derivative)
            projection = np.eye(2) - np.outer(unit, unit)
            block[1:, 1:] += weight * gap / radius * np.diag(scale) @ projection @ np.diag(scale)
            if fault == 'uncoupled':
                block[0, 1:] = block[1:, 0] = 0
        hessian += rows.T @ block @ rows
        grad += rows.T @ slope
    return hessian, grad, np.linalg.solve(hessian, -grad)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        mjm = mujoco.MjModel.from_xml_string(XML)
        program = _build(loader.put_model(mjm).cast(np.float32))
        yield request.param, mjm, program, metrics, metrics.Tolerances.load()


@pytest.fixture(scope='module', params=[1, 7, 129])
def batch(backend, request, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing

    level, mjm, program, metrics, tols = backend
    cases = [_case(mjm, lane) for lane in range(request.param)]
    fields = {name: np.stack([getattr(case, name) for case in cases]) for name in program.reads}
    chunks = []
    for args in program.batches(SimpleNamespace(nenv=len(cases), **fields)):
        if level == 'nki':
            with _testing.simulator_only():
                actual = program.simulate_batch(*args)
        else:
            actual, seconds, counts = compile_program(program, args, tmp_path_factory.mktemp('cone'))
        assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in actual)
        chunks.append(actual)
    matrix, lower, grad, search = [np.concatenate(parts)[:len(cases), 0] for parts in zip(*chunks, strict=True)]
    results = []
    for lane, case in enumerate(cases):
        expected, gradient, direction = _dense(mjm, case)
        got_grad, got_search = grad[lane, :, 0], search[lane, :, 0]
        checks = metrics.check_newton_direction(mjm, case.data, case.qacc, KEY, tols, 'kernel',
                                                search=got_search, grad=got_grad)
        rules = {check.field: check for check in checks}
        results.append(SimpleNamespace(case=case, matrix=matrix[lane], lower=lower[lane], grad=got_grad,
                                       search=got_search, expected=expected, gradient=gradient, direction=direction,
                                       rules=rules))
    return results


def _ratio(actual, expected, floor=1., tol=BOUND):
    return np.max(np.abs(actual - expected) / ((np.abs(expected) + floor) * tol))


def test_curvature_and_factor(batch):
    peak = 0.
    for result in batch:
        peak = max(peak, _ratio(result.matrix, result.expected),
                   _ratio(result.lower, np.linalg.cholesky(result.expected)))
        np.testing.assert_array_equal(np.triu(result.lower, 1), 0)
    assert peak <= 1


@pytest.mark.parametrize('field', ['grad', 'search'])
def test_direction_fields(batch, field):
    peak = 0.
    for lane, result in enumerate(batch):
        rule = result.rules['newton:' + field]
        assert rule.ok, (lane, rule.line())
        expected = result.gradient if field == 'grad' else result.direction
        actual = getattr(result, field)
        peak = max(peak, _ratio(actual, expected, rule.floor, rule.tol))
        np.testing.assert_array_equal(actual[result.case.order:], 0.)
    assert peak <= 1


def test_mixed_solve_and_counterexamples(backend, batch):
    _, mjm, _, _, _ = backend
    if len(batch) > 1:
        assert {result.case.order for result in batch} == {2, 3, 4}
        assert not batch[3].case.force.any()
    peak = condition = 0.
    for result in batch:
        order = result.case.order
        condition = max(condition, np.linalg.cond(result.expected[:order, :order], np.inf))
        matrix, grad, search = (value.astype(np.float64) for value in (result.matrix, result.grad, result.search))
        scale = abs(matrix) @ abs(search) + abs(grad) + 1
        peak = max(peak, np.max(abs(matrix @ search + grad) / (BOUND * scale)))
    assert condition <= 64 and peak <= 1
    witness = batch[0]
    for fault in ('uncoupled', 'stale'):
        wrong, gradient, direction = _dense(mjm, witness.case, fault)
        offdiag = np.tril_indices(4, -1)
        assert _ratio(witness.matrix[offdiag], wrong[offdiag]) > 1
        rule = witness.rules['newton:search']
        assert _ratio(direction, witness.direction, rule.floor, rule.tol) > 1
        if fault == 'stale':
            rule = witness.rules['newton:grad']
            assert _ratio(gradient, witness.gradient, rule.floor, rule.tol) > 1
