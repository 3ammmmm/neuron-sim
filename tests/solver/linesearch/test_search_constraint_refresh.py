"""Replay one accepted search point on a unit slide with a unit-friction cone."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.solver_linesearch import reference as search
from neuron_sim.solver.core.solver_common.reference import init_context, update_constraint


def refresh_inputs(dtype, cases, budget=2, solver='Newton'):
    """Build model, batched data, start and direction without running MuJoCo or the NumPy reference."""
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option cone="elliptic" solver="{solver}" ls_iterations="{budget}" tolerance="1e-8"/>
      <worldbody><geom type="plane" size="1 1 1"/><body pos="0 0 .09">
        <joint name="slide" type="slide" frictionloss="1" range="-1 1"/>
        <geom size=".1" mass="1"/></body></worldbody>
      <equality><joint joint1="slide"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(cases), model, dtype)
    assert data.efc_D.shape == (len(cases), 7)
    np.testing.assert_array_equal(data.M, 1)
    np.testing.assert_array_equal(data.contact_friction[..., :2], 1)
    start = np.full_like(data.qacc, .25)
    direction = np.ones_like(start)
    smooth = start.copy()
    diagonal = np.ones_like(data.efc_D)
    loss = np.zeros_like(diagonal)
    enabled = np.ones_like(data.efc_active)
    enabled[:, 3] = False
    residual = np.empty_like(diagonal)
    jac = np.empty_like(diagonal)
    for env, case in enumerate(cases):
        if case in ('earlier', 'reject', 'idle'):
            center = 1.75 if case == 'earlier' else .375
            smooth[env] += 3.5 if case == 'earlier' else 1.5
            diagonal[env, 1], loss[env, 1] = 8, 1
            residual[env] = [.5, -center, -.5, -8, 0, .75, 1]
            jac[env] = [1, 1, 0, 2, 1.25, .75, 1]
            if case == 'idle':
                direction[env] = 0
                enabled[env, 4:] = False
        else:
            assert case in ('enter', 'leave')
            loss[env, 1] = .25
            residual[env] = [.5, -.875, .5, -8, -2, .75, 1]
            jac[env] = [1, 1, -1, 2, 1, 0, 0]
            smooth[env] += 1.25 if case == 'enter' else 5.5
            if case == 'leave':
                residual[env, 1:] += jac[env, 1:]
                jac[env, 1:] *= -1
    data = data.replace(efc_J=jac[..., None], efc_aref=jac * start - residual, efc_D=diagonal,
                        efc_active=enabled, efc_frictionloss=loss, qacc_smooth=smooth, qfrc_smooth=smooth)
    return model, data, start, direction


def _point(data, qacc):
    """Closed form: project the negative residual onto the circular unit cone."""
    jac = data.efc_J[..., 0].astype(float)
    jar = jac * qacc - data.efc_aref
    force = np.zeros_like(jar)
    active = np.zeros_like(data.efc_active)
    active[:, 0] = True
    force[:, 0] = -jar[:, 0]
    weight, cap = data.efc_D[:, 1].astype(float), data.efc_frictionloss[:, 1].astype(float)
    force[:, 1] = np.clip(-weight * jar[:, 1], -cap, cap)
    active[:, 1] = abs(force[:, 1]) < cap
    active[:, 2] = jar[:, 2] < 0
    force[:, 2] = np.maximum(-jar[:, 2], 0)
    normal, tangent = -jar[:, 4], -jar[:, 5:]
    radius = np.linalg.norm(tangent, axis=1)
    active[:, 4:] = (normal > radius)[:, None] & data.efc_active[:, 4:]
    force[:, 4] = np.maximum.reduce([normal, (normal + radius) / 2, np.zeros_like(normal)])
    force[:, 5:] = tangent * np.minimum(1, force[:, 4] / radius)[:, None]
    force[~data.efc_active] = 0
    constraint = -(force * (jar + .5 * force / data.efc_D)).sum(axis=1)
    gauss = .5 * (qacc[:, 0] - data.qacc_smooth[:, 0])**2
    return dict(qacc=qacc, Ma=qacc, Jaref=jar, active=active, efc_force=force,
                qfrc_constraint=(jac * force).sum(axis=1, keepdims=True), gauss=gauss,
                cost=constraint + gauss, constraint=constraint)


def _check(ctx, expected, dtype, solver):
    for name, value in expected.items():
        actual = ctx.cost - ctx.gauss if name == 'constraint' else getattr(ctx, name)
        assert actual.dtype == (np.bool_ if name == 'active' else dtype), name
        if name in ('efc_force', 'qfrc_constraint', 'qacc'):
            assert_fields({name: actual}, {name: value}, f'solve_{solver.lower()}@training', dtype=dtype)
        else:
            np.testing.assert_array_equal(actual, value.astype(actual.dtype), strict=True, err_msg=name)


def _record(monkeypatch):
    probes = []
    probe = search._probe

    def record(evaluate, alpha, active, previous):
        point = probe(evaluate, alpha, active, previous)
        probes.append((active.copy(), point))
        return point

    monkeypatch.setattr(search, '_probe', record)
    return probes


def _trace(data, start, cases):
    """Unit slide: curvature is mass + quadratic rows + middle-cone gap curvature."""
    jac = data.efc_J[..., 0].astype(float)
    alpha = np.zeros(len(cases))
    traces = [[] if case == 'idle' else [0.] for case in cases]
    for index in range(2):
        qacc = start + alpha[:, None]
        point = _point(data, qacc)
        slope = (qacc - data.qacc_smooth - point['qfrc_constraint'])[:, 0]
        curvature = 1 + (point['active'] * data.efc_D * jac**2).sum(axis=1)
        middle = ~point['active'][:, 4] & (point['efc_force'][:, 4] > 0)
        gap_rate = jac[:, 4] - np.linalg.norm(jac[:, 5:], axis=1)
        curvature += .5 * middle * gap_rate**2
        alpha -= slope / curvature
        for env, case in enumerate(cases):
            if case == 'earlier' or (index == 0 and case != 'idle'):
                traces[env].append(alpha[env])
    return traces


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('solver', ['CG', 'Newton'])
@pytest.mark.parametrize('budget,cases', [
    (2, ('reject',)), (3, ('earlier',)), (2, ('enter',)), (2, ('leave',)),
    (2, ('leave', 'reject', 'idle', 'enter', 'reject')),
    (3, ('idle', 'earlier', 'earlier')),
])
def test_refresh(monkeypatch, dtype, solver, budget, cases):
    model, data, start, direction = refresh_inputs(dtype, cases, budget, solver)
    ctx = replace(init_context(model, data, start), search=direction)
    origin = _point(data, start.astype(float))
    _check(ctx, origin, dtype, solver)
    probes = _record(monkeypatch)
    result, alpha, delta = search.linesearch_result(model, data, ctx)
    assert alpha.dtype == delta.dtype == result.efc_force.dtype == result.cost.dtype == dtype
    last = np.zeros(len(cases))
    best = np.zeros_like(last)
    change = np.zeros_like(last)
    for mask, point in probes:
        trial = np.where(mask, point.alpha, 0).astype(float)
        difference = _point(data, start + trial[:, None] * direction)['cost'] - origin['cost']
        np.testing.assert_array_equal(point.cost[mask], difference[mask])
        last[mask] = trial[mask]
        better = difference < change
        best[better], change[better] = trial[better], difference[better]
    traces = _trace(data, start, cases)
    for env, case in enumerate(cases):
        trace = [point.alpha[env] for mask, point in probes if mask[env]]
        np.testing.assert_array_equal(trace, traces[env])
        assert (best[env] != last[env]) == (case in ('reject', 'earlier'))
        assert (best[env] == 0) == (case in ('reject', 'idle'))
    np.testing.assert_array_equal(alpha, best)
    np.testing.assert_array_equal(delta, change)
    expected = _point(data, start + best[:, None] * direction)
    expected['prev_cost'] = origin['cost']
    _check(result, expected, dtype, solver)
    step = alpha[:, None] * direction
    stale_step = np.where(best == last, 0, last).astype(dtype)
    trial_ctx = init_context(model, data, start + stale_step[:, None] * direction)
    committed = replace(ctx, qacc=start + step, Ma=ctx.Ma + step, efc_force=trial_ctx.efc_force,
                        active=trial_ctx.active, qfrc_constraint=trial_ctx.qfrc_constraint,
                        Jaref=ctx.Jaref + data.efc_J[..., 0] * step)
    _check(update_constraint(model, data, committed), expected, dtype, solver)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case,field', [
    ('reject', 'Jaref'), ('earlier', 'efc_force'), ('reject', 'cost'),
    ('enter', 'efc_force'), ('leave', 'active'), ('enter', 'active'),
])
def test_reject_stale_field(dtype, case, field):
    budget = 3 if case == 'earlier' else 2
    model, data, start, direction = refresh_inputs(dtype, [case], budget)
    ctx = replace(init_context(model, data, start), search=direction)
    result, alpha, _ = search.linesearch_result(model, data, ctx)
    expected = _point(data, start.astype(float) + alpha[:, None] * direction)
    _check(result, expected, dtype, 'Newton')
    stale = ctx
    if case in ('reject', 'earlier'):
        last = _trace(data, start, [case])[0][-1]
        stale = init_context(model, data, start + dtype(last) * direction)
    corrupted = replace(result, **{field: getattr(stale, field)})
    with pytest.raises(AssertionError, match=field):
        _check(corrupted, expected, dtype, 'Newton')
