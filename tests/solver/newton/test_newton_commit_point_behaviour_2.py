from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.core.test_newton_pyramidal_curvature import c_probe


def problem(target, change):
    budget = 2 if change.startswith('reject') else 4
    impedance, stiffness = ('.9375', 15) if change == 'reject-contact' else ('.5', 8)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="Newton" gravity="0 0 0" cone="pyramidal" jacobian="dense" ls_iterations="{budget}"/>
      <default><geom solimp="{impedance} {impedance} .001" solref="-{stiffness} -1"/></default>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body><joint type="slide"/><joint type="slide" axis="1 0 0"/>
          <geom mass="1" size=".1" contype="0" conaffinity="0"/>
          <body pos="0 0 -1.0625">
            <joint type="slide" range="-1 1" solimplimit=".875 .875 .001" solreflimit="-7 -1"/>
            <geom mass="1" size=".125"/>
          </body>
        </body>
      </worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[2] = 1.125
    mujoco.mj_forward(mjm, source)
    optimum, _ = c_probe(mjm, source, target)
    mujoco.mj_mulM(mjm, source, source.qfrc_applied, target)
    source.qfrc_applied[:] -= optimum.qfrc_constraint
    mujoco.mj_forward(mjm, source)
    return mjm, source


def check_curvature(mjm, probe, model, data, ctx, rows, families):
    jac = probe.efc_J.reshape(probe.nefc, mjm.nv)
    quadratic = probe.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    empty = data.replace(M=np.zeros_like(data.M))
    combined = mass_base(model, data)[0]
    reference = np.empty_like(combined, dtype=np.float64)
    for axis, column in zip(np.eye(mjm.nv), reference, strict=True):
        mujoco.mj_mulM(mjm, probe, column, axis)
    assert reference[0, 2] != 0

    def compare(actual, expected):
        assert actual.dtype == data.dtype
        for axis in np.eye(mjm.nv, dtype=data.dtype):
            testing.assert_fields({'qfrc_smooth': (actual @ axis)[None]},
                                  {'qfrc_smooth': (expected @ axis)[None]}, 'acceleration', dtype=data.dtype)

    compare(combined, reference)
    for family in families:
        mask = np.zeros_like(ctx.active)
        mask[0, rows[family]] = True
        block = _curvature(model, empty, replace(ctx, active=ctx.active & mask))[0]
        expected = np.zeros_like(reference)
        for row in np.flatnonzero(family & quadratic):
            expected += probe.efc_D[row] * np.outer(jac[row], jac[row])
        if (family & quadratic).any():
            assert expected[2, 2] > 0
        compare(block, expected)
        combined += block
        reference += expected
    compare(combined, reference)
    compare(_curvature(model, data, ctx)[0], reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('change,start,target', [
    ('limit', [14, 8, -17], [-4, 8, 1]),
    ('limit', [-20, 8, 17], [0, 8, -3]),
    ('contact', [8, 12, 1], [-2, 12, 1]),
    ('contact', [-10, 12, 1], [2, 12, 1]),
    ('reject-limit', [0, 8, -3], [-8, 8, 5]),
    ('reject-contact', [4, 0, 1], [-2, 0, 1]),
], ids=['limit-on', 'limit-off', 'edges-on', 'edges-off', 'reject-limit', 'reject-contact'])
def test_accepted_curvature(dtype, change, start, target, monkeypatch):
    reject = change.startswith('reject')
    target = np.array(target, dtype=np.float64)
    mjm, source = problem(target, change)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    rows = np.flatnonzero(data.efc_active[0])
    limit = source.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
    edges = source.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    assert source.ncon == 1 and source.nefc == 5 and limit.sum() == 1
    np.testing.assert_array_equal(np.flatnonzero(edges), source.contact[0].efc_address + np.arange(4))
    np.testing.assert_array_equal(data.efc_type[0, rows], source.efc_type)
    np.testing.assert_array_equal(data.efc_id[0, rows], source.efc_id)
    np.testing.assert_array_equal(data.efc_J[0, rows], source.efc_J.reshape(-1, mjm.nv))

    qacc = np.array([start], dtype=dtype)
    search = np.sign(target - qacc).astype(dtype)
    ctx = replace(init_context(model, data, qacc), search=search)
    inputs = model, data, ctx
    trace, selected, delta = observe(inputs, monkeypatch)
    steps = [alpha for _, _, alpha in trace]
    assert selected in steps
    if not reject:
        steps.append(steps[1] / 2)
    assert selected in steps[:-1] and selected != steps[-1]
    assert (selected == 0) == reject
    assert delta == 0 if reject else delta < 0
    endpoint = (qacc + selected * search)[0].astype(np.float64)
    np.testing.assert_array_equal(endpoint, start if reject else target)
    initial, _ = c_probe(mjm, source, qacc[0].astype(np.float64))
    last, _ = c_probe(mjm, source, (qacc + steps[-1] * search)[0].astype(np.float64))
    probe, residual = c_probe(mjm, source, endpoint)
    assert np.all(np.abs(residual) >= 1)
    changed = probe.efc_state != initial.efc_state
    stale = probe.efc_state != last.efc_state
    if reject:
        assert not changed.any()
        np.testing.assert_array_equal(stale, limit if change == 'reject-limit' else edges)
    elif change == 'limit':
        np.testing.assert_array_equal(changed, limit)
        assert stale[limit].all()
    else:
        assert not changed[limit].any() and 0 < changed[edges].sum() < edges.sum()
        assert stale[edges].any()

    accepted, alpha, _ = linesearch_result(*inputs)
    np.testing.assert_array_equal(alpha, [selected])
    np.testing.assert_array_equal(accepted.qacc[0], endpoint)
    np.testing.assert_array_equal(accepted.Jaref[0, rows], residual)
    active = np.zeros_like(data.efc_active)
    active[0, rows] = probe.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    if change in ('limit', 'contact'):
        assert active[0, rows[edges]].any()
    if change == 'contact':
        assert active[0, rows[limit]].all()
    np.testing.assert_array_equal(accepted.active, active)
    trial_force = np.zeros_like(data.efc_force)
    trial_force[0, rows] = last.efc_force
    commit = newton_commit_point(model, data.replace(efc_force=trial_force), qacc, search, alpha)
    np.testing.assert_array_equal(commit.qacc, accepted.qacc)
    for force in (accepted.efc_force, commit.efc_force):
        testing.assert_fields({'efc_force': force[:, rows]}, {'efc_force': probe.efc_force[None]},
                              'solve_newton@training', dtype=dtype)
    check_curvature(mjm, probe, model, data, accepted, rows, (limit, edges))
