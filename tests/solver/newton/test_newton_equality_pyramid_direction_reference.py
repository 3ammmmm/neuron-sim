# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: one mixed Newton direction.
import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.primitives.test_chol import check_residual
from tests.solver.core.test_newton_pyramidal_curvature import c_probe

KEY = 'solve_newton@training'


@pytest.fixture(scope='module')
def assembled():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="pyramidal" solver="Newton" jacobian="dense"/>
      <worldbody><geom type="plane" size="1 1 .125"/>
        <body name="ball" pos="0 0 .18359375"><freejoint/>
          <geom pos="0 0 -.0625" size=".125" mass="1"/></body>
      </worldbody><equality><connect body1="ball" anchor="0 0 .25"/></equality>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    source.efc_force.fill(0)
    assert (source.ncon, source.ne, source.nefc) == (1, 3, 7)
    assert source.contact[0].efc_address == source.ne
    np.testing.assert_array_equal(source.efc_type[:source.ne], mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    np.testing.assert_array_equal(source.efc_type[source.ne:], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
    np.testing.assert_array_equal(source.efc_id, 0)
    return mjm, source


def reference(mjm, probe, point):
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, probe, mass)
    grad = mass @ point - probe.qfrc_smooth - probe.qfrc_constraint
    equality, pyramid = np.zeros_like(mass), np.zeros_like(mass)
    for row, jac in enumerate(probe.efc_J.reshape(probe.nefc, mjm.nv)):
        if probe.efc_state[row] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC:
            block = equality if row < probe.ne else pyramid
            block += probe.efc_D[row] * np.outer(jac, jac)
    return mass, equality, pyramid, grad


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('components, edges', [
    ((64, 2, -4), (False, True, True, True)),
    ((1, -64, -4), (True, True, True, False)),
    ((1, 2, -4), (True, True, True, True)),
    ((1, 2, 64), (False, False, False, False)),
], ids=['first-pair', 'second-pair', 'all-edges', 'equality-only'])
def test_shared_direction(assembled, dtype, components, edges, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = assembled
    frame = source.contact[0].frame.reshape(3, 3)
    point = np.zeros(mjm.nv, dtype=dtype)
    point[:3] = components @ frame[[1, 2, 0]]
    probe, _ = c_probe(mjm, source, point.astype(np.float64))
    active = probe.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(active, [True] * source.ne + list(edges))

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    ctx = init_context(model, data, point[None])
    np.testing.assert_array_equal(ctx.active[0], active)
    grad = newton_generalized_gradient(model, data, ctx.qacc, ctx.efc_force).grad
    eq, contact = slice(None, source.ne), slice(source.ne, source.nefc)
    base = equality_curvature(mass_base(model, data), data.efc_J[:, eq], data.efc_D[:, eq], ctx.active[:, eq])
    jac = data.efc_J[:, contact]
    weights = np.where(ctx.active[:, contact], data.efc_D[:, contact], 0)
    system = base + jac.swapaxes(1, 2) @ (weights[..., None] * jac)
    search = newton_direction(system, grad)
    assert system.dtype == grad.dtype == search.dtype == dtype
    assert search[0] @ grad[0] < 0

    mass, equality, pyramid, expected_grad = reference(mjm, probe, point)
    if dtype == np.float64:
        expected = np.linalg.solve(mass + equality + pyramid, -expected_grad)
        testing.assert_fields({'qacc': search[0]}, {'qacc': expected}, KEY, dtype=dtype)
    level = point.dtype.name
    tols = metrics.Tolerances.load()
    results = metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=search[0], grad=grad[0])
    assert all(result.ok for result in results), [result.line() for result in results]
    check_residual(system, search[..., None], -grad[..., None], level)
    if any(edges):
        assert np.any((equality.diagonal() > 0) & (pyramid.diagonal() > 0))
        for missing, remaining in (('pyramid', equality), ('equality', pyramid)):
            incomplete = np.linalg.solve(mass + remaining, -expected_grad)
            score, = metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=incomplete)
            assert not score.ok, f'Direction still passes without {missing} curvature'
