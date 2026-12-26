# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: mixed endpoint replay.
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.solver.newton.test_friction_pyramid_direction import KEY, QUADRATIC, reference
from tests.solver.newton.test_newton_equality_pyramid_next import endpoints
from tests.primitives.test_chol import check_residual
from tests.solver.core.test_newton_pyramidal_curvature import c_probe


@pytest.fixture(scope='module')
def assembled():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="pyramidal" solver="Newton" jacobian="dense" ls_iterations="3"/>
      <worldbody><geom type="plane" size="1 1 .125"/>
        <body pos="0 0 .12109375">
          <joint type="slide" axis="1 0 0" frictionloss="32"/>
          <joint type="slide" axis=".6 .8 0"/>
          <joint type="slide" axis="0 0 1"/>
          <geom size=".125" mass="2"/>
        </body>
      </worldbody>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    source.efc_force.fill(0)
    assert (source.ne, source.nf, source.ncon, source.nefc) == (0, 1, 1, 5)
    assert source.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    np.testing.assert_array_equal(source.efc_type[1:], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    assert np.any(jac[0] * jac[1:])
    return mjm, source


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('start, search, changes', [
    pytest.param((10, 1, -4), (-1, 0, 0), (True, False), id='friction'),
    pytest.param((0, 64, -4), (0, -1, 0), (False, True), id='pyramid'),
])
def test_mixed_search(assembled, dtype, start, search, changes, monkeypatch):
    mjm, source = assembled
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    start, search = np.array([start], dtype), np.array([search], dtype)
    selected, last = endpoints(model, data, start, search, monkeypatch)
    ctx = replace(init_context(model, data, start), search=search)
    refreshed, alpha, _ = linesearch_result(model, data, ctx)
    expected, trial = start + selected * search, start + last * search
    point = check_next(assembled, model, data, start, search, alpha, expected, trial, [changes], monkeypatch)
    testing.assert_fields({'qacc': refreshed.qacc, 'efc_force': refreshed.efc_force}, point._asdict(), KEY, dtype=dtype)


PATHS = {
    'loss': (4, 24, -3, (True, False)),
    'edges': (4, 96, -8, (False, True)),
    'both': (4, -96, 15, (True, True)),
    'zero': (2, 32, -14, (False, False)),
}
BATCH = ('zero', 'both', 'edges', 'loss', 'both', 'zero', 'loss')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('lanes', [(name,) for name in PATHS] + [BATCH], ids=[*PATHS, 'batch'])
def test_budget_replay(assembled, dtype, lanes, monkeypatch):
    mjm, source = assembled
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(lanes), model, dtype)
    start, search, expected, trial = np.zeros((4, len(lanes), mjm.nv), dtype)
    alpha = np.empty(len(lanes), dtype)
    changes = []
    for lane, name in enumerate(lanes):
        budget, scale, offset, changed = PATHS[name]
        record = accepted_budget_witness(budget)
        changes.append(changed)
        for target, endpoint in ((start, record.start), (expected, record.accepted), (trial, record.last_trial)):
            target[lane] = (scale * endpoint.qacc.item() + offset, 0, -4)
        search[lane, 0] = scale * record.search.item()
        alpha[lane] = record.accepted.probe.alpha
        assert (alpha[lane] == 0) == (budget == 2)
        assert alpha[lane] != record.last_trial.probe.alpha
    check_next(assembled, model, data, start, search, alpha, expected, trial, changes, monkeypatch)


def check_next(assembled, model, data, start, search, alpha, expected, trial, changes, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = assembled
    dtype = start.dtype
    data = data.replace(efc_force=init_context(model, data, trial).efc_force)
    point = newton_commit_point(model, data, start, search, alpha)
    ctx = init_context(model, data, point.qacc)
    grad = newton_generalized_gradient(model, data, *point).grad
    mass = mass_base(model, data)
    loss = friction_curvature(data.efc_J[:, 0], data.efc_D[:, 0], data.efc_frictionloss[:, 0], ctx.Jaref[:, 0])
    jac = data.efc_J[:, 1:]
    weights = np.where(ctx.active[:, 1:], data.efc_D[:, 1:], 0)
    contact = jac.swapaxes(1, 2) @ (weights[..., None] * jac)
    system = mass + loss + contact
    direction = newton_direction(system, grad)
    assert direction.dtype == grad.dtype == system.dtype == dtype
    np.testing.assert_array_equal(point.qacc[alpha == 0], start[alpha == 0])
    check_residual(system, direction[..., None], -grad[..., None], dtype.name)
    tols = metrics.Tolerances.load()
    for lane, acc in enumerate(expected.astype(np.float64)):
        probe, _ = c_probe(mjm, source, acc)
        base, friction, pyramid, gradient = reference(mjm, probe, acc)
        assert base[0, 1] != 0 and pyramid[0, 0] > 0
        np.testing.assert_array_equal(ctx.active[lane], probe.efc_state == QUADRATIC)
        testing.assert_fields({'qacc': point.qacc[lane], 'efc_force': point.efc_force[lane]},
                              {'qacc': acc, 'efc_force': probe.efc_force}, KEY, dtype=dtype)
        for actual, target in ((mass[lane], base), (loss[lane], friction), (contact[lane], pyramid)):
            testing.assert_fields({'qfrc_smooth': actual}, {'qfrc_smooth': target}, 'acceleration', dtype=dtype)
        args = mjm, source, point.qacc[lane], KEY, tols, dtype.name
        scores = metrics.check_newton_direction(*args, search=direction[lane], grad=grad[lane])
        assert all(score.ok for score in scores), [score.line() for score in scores]
        assert direction[lane] @ grad[lane] < 0
        if dtype == np.float64:
            dense = np.linalg.solve(base + friction + pyramid, -gradient)
            testing.assert_fields({'qacc': direction[lane]}, {'qacc': dense}, KEY, dtype=dtype)
        for previous in (start, trial):
            old = previous[lane].astype(np.float64)
            stale, _ = c_probe(mjm, source, old)
            _, old_loss, old_contact, old_grad = reference(mjm, stale, old)
            changed = (np.any(old_loss != friction), np.any(old_contact != pyramid))
            if previous is start:
                assert changed == changes[lane]
                if alpha[lane] == 0:
                    continue
            assert any(changed)
            stale_systems = [(old_loss, old_contact, old_grad), (friction, pyramid, old_grad)]
            if changed[0]:
                stale_systems.append((old_loss, pyramid, gradient))
            if changed[1]:
                stale_systems.append((friction, old_contact, gradient))
            for loss_block, contact_block, rhs in stale_systems:
                wrong = np.linalg.solve(base + loss_block + contact_block, -rhs)
                score, = metrics.check_newton_direction(*args, search=wrong)
                assert not score.ok, score.line()
    return point
