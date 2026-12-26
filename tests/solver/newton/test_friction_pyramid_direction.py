# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: split friction and pyramid terms.
import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.primitives.test_chol import check_residual
from tests.solver.core.test_newton_pyramidal_curvature import c_probe

KEY = 'solve_newton@training'
QUADRATIC = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
SATISFIED = mujoco.mjtConstraintState.mjCNSTRSTATE_SATISFIED
LINEAR_POS = mujoco.mjtConstraintState.mjCNSTRSTATE_LINEARPOS
LINEAR_NEG = mujoco.mjtConstraintState.mjCNSTRSTATE_LINEARNEG


@pytest.fixture(scope='module')
def assembled():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="pyramidal" solver="Newton" jacobian="dense"/>
      <worldbody><geom type="plane" size="1 1 .125"/>
        <body pos="0 0 .12109375">
          <joint type="slide" axis="1 0 0" frictionloss="32"/>
          <joint type="slide" axis="0 1 0"/>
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
    assert (source.ncon, source.nf, source.nefc) == (1, 1, 5)
    assert source.contact[0].efc_address == source.nf
    assert source.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
    np.testing.assert_array_equal(source.efc_type[1:], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
    np.testing.assert_array_equal(source.efc_id, 0)
    return mjm, source


def reference(mjm, probe, point):
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, probe, mass)
    grad = mass @ point - probe.qfrc_smooth - probe.qfrc_constraint
    friction, pyramid = np.zeros_like(mass), np.zeros_like(mass)
    for row, jac in enumerate(probe.efc_J.reshape(probe.nefc, mjm.nv)):
        if probe.efc_state[row] == QUADRATIC:
            block = friction if row < probe.nf else pyramid
            block += probe.efc_D[row] * np.outer(jac, jac)
    return mass, friction, pyramid, grad


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('qacc, segment, inactive', [
    pytest.param((.5, 1, -4), QUADRATIC, (), id='all-edges'),
    pytest.param((.5, 64, -4), QUADRATIC, (0,), id='first-off'),
    pytest.param((-.5, -64, -4), QUADRATIC, (1,), id='second-off'),
    pytest.param((.5, 0, 10), QUADRATIC, (3,), id='shared-pair-split'),
    pytest.param((-64, 1, -4), LINEAR_NEG, (2,), id='linear-negative'),
    pytest.param((64, 1, -4), LINEAR_POS, (3,), id='linear-positive'),
    pytest.param((.5, 1, 64), QUADRATIC, (0, 1, 2, 3), id='friction-only'),
])
def test_shared_direction(assembled, dtype, qacc, segment, inactive, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = assembled
    point = np.array(qacc, dtype=dtype)
    probe, _ = c_probe(mjm, source, point.astype(np.float64))
    edges = [SATISFIED if edge in inactive else QUADRATIC for edge in range(4)]
    np.testing.assert_array_equal(probe.efc_state, [segment, *edges])

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    ctx = init_context(model, data, point[None])
    np.testing.assert_array_equal(ctx.active[0], probe.efc_state == QUADRATIC)
    testing.assert_fields({'efc_force': ctx.efc_force[0]}, {'efc_force': probe.efc_force}, KEY, dtype=dtype)
    grad = newton_generalized_gradient(model, data, ctx.qacc, ctx.efc_force).grad
    loss = friction_curvature(data.efc_J[:, 0], data.efc_D[:, 0], data.efc_frictionloss[:, 0], ctx.Jaref[:, 0])
    jac = data.efc_J[:, 1:]
    weights = np.where(ctx.active[:, 1:], data.efc_D[:, 1:], 0)
    contact = jac.swapaxes(1, 2) @ (weights[..., None] * jac)
    system = mass_base(model, data) + loss + contact
    search = newton_direction(system, grad)
    assert system.dtype == grad.dtype == search.dtype == dtype
    assert search[0] @ grad[0] < 0

    level = point.dtype.name
    tols = metrics.Tolerances.load()
    results = metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=search[0], grad=grad[0])
    assert all(result.ok for result in results), [result.line() for result in results]
    check_residual(system, search[..., None], -grad[..., None], level)
    mass, friction, pyramid, expected_grad = reference(mjm, probe, point)
    if dtype == np.float64:
        expected = np.linalg.solve(mass + friction + pyramid, -expected_grad)
        testing.assert_fields({'qacc': search[0]}, {'qacc': expected}, KEY, dtype=dtype)
    if segment == QUADRATIC and QUADRATIC in edges:
        assert friction[0, 0] > 0 and pyramid[0, 0] > 0
        for missing, remaining in (('friction', pyramid), ('pyramid', friction)):
            incomplete = np.linalg.solve(mass + remaining, -expected_grad)
            score, = metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=incomplete)
            assert not score.ok, f'Direction still passes without {missing} curvature'
