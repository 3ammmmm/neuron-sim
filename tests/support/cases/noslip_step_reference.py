"""Paired C trajectories and same-input checks of the Newton/post-solve split."""

from copy import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection
from tests.rigid.core.test_moving_support_friction_reference import _fields
from tests.solver.sleep.test_newton_islands_reference import TABLE, c_reference, metrics, mjref


@dataclass(frozen=True)
class Step:
    source: mujoco.MjData
    baseline: mujoco.MjData
    solved: mujoco.MjData
    advanced: mujoco.MjData
    slip: np.ndarray
    next_slip: np.ndarray
    wrench: np.ndarray
    power: float
    max_ratio: float


def _scene(case, dtype):
    slides = '<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>'
    model = mujoco.MjModel.from_xml_string(f'''
    <mujoco>
      <option solver="Newton" cone="elliptic" jacobian="dense" timestep=".002">
        <flag island="disable"/>
      </option>
      <default><geom friction=".5 .005 .0001"/></default>
      <worldbody>
        <body name="support">{slides if case == 'moving' else ''}
          <geom type="box" mass="2" size="1 1 .0625"/>
        </body>
        <body name="load" pos="0 0 .1875">{slides}<joint type="slide" axis="0 0 1"/>
          <geom type="sphere" mass="1" size=".125"/>
        </body>
      </worldbody>
    </mujoco>''')
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    state = mujoco.MjData(model)
    state.qpos[-1] = -.002
    state.qfrc_applied[-3:-1] = (1, -.5)
    if case == 'moving':
        state.qvel[:] = .4, -.2, .375, -.1875, 0
    elif case == 'sliding':
        state.qvel[:2] = .04, -.02
    elif case == 'saturated':
        state.qvel[:2] = .8, -.4
    elif case not in ('rest', 'release'):
        raise ValueError(case)
    return model, state


def _rows(model, source, data):
    collision = copy(source)
    mujoco.mj_collision(model, collision)
    contacts = mjref.contacts(model, collision)
    replay = metrics.replay32_source(model, collision.geom_xpos, collision.geom_xmat, contacts)
    match = metrics.match_contacts(model, [contacts], vars(data), 'contact_assemble', TABLE.for_model('custom'),
                                   data.dtype.name, data.dtype, params=True, pointwise=True, replay=[replay])
    for report in match.results:
        assert report.ok, report.line()
    rows = np.flatnonzero(data.efc_active[0])
    assert rows.size == source.nefc == 3 * source.ncon == 3 * collision.ncon
    np.testing.assert_array_equal(data.efc_type[0, rows], source.efc_type)
    for row, owner in zip(rows, source.efc_id, strict=True):
        assert match.slot_to_mj[0][data.efc_id[0, row]] == owner
    return rows


def _correct(engine, data, rows, enabled):
    """One isotropic contact: solve J M^-1 J.T f = aref - J a_smooth on the fixed-normal disk."""
    if not enabled:
        return data
    force = data.efc_force.copy()
    mass = engine.body_mass[engine.dof_bodyid]
    if rows.size:
        tangent = data.efc_J[0, rows[1:]]
        mobility = (tangent / mass) @ tangent.T
        np.testing.assert_array_equal(mobility, mobility[0, 0] * np.eye(2))
        trial = (data.efc_aref[0, rows[1:]] - tangent @ data.qacc_smooth[0]) / mobility[0, 0]
        slot = data.efc_id[0, rows[0]]
        force[0, rows[1:]] = friction_disk_projection(
            force[0, rows[0]], data.contact_friction[0, slot, 0], trial, np.bool_(True))
    joint = force @ data.efc_J[0]
    return data.replace(efc_force=force, qfrc_constraint=joint, qacc=data.qacc_smooth + joint / mass)


def _ratio(field, got, want, dtype, scale=None):
    scale = np.abs(want) if scale is None else scale
    error = np.abs(np.asarray(got, np.float64) - want)
    ratio = np.max(error / (16 * np.finfo(dtype).eps * (1 + scale)), initial=0.)
    assert ratio <= 1, (field, got, want, ratio)
    return float(ratio)


def _check_solve(model, source, result, rows):
    reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, result.dtype.name,
                                  qacc=result.qacc[0], efc_force=result.efc_force[0, rows],
                                  qfrc_constraint=result.qfrc_constraint[0])
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()


def _step(model, active, engine, state, dtype):
    if dtype == np.float32:
        mjref.round_data_f32(state)
    source, baseline = c_reference(model, state, dtype)
    enabled = active.opt.noslip_iterations > 0
    post_source, solved = c_reference(active, state, dtype) if enabled else (source, copy(baseline))
    entry = loader.put_data(model, [source], engine, dtype)
    data = contact_assemble.run(engine, entry)
    rows = _rows(model, source, data)
    result = solve_newton.run(engine, data)
    assert result.qacc.dtype == dtype and not result.overflow_count.any()
    _check_solve(model, source, result, rows)
    if enabled:
        _check_solve(active, post_source, _correct(engine, result, rows, True), rows)

    force = np.zeros_like(data.efc_force)
    force[0, rows] = baseline.efc_force
    seed = data.replace(efc_force=force, qacc=baseline.qacc.astype(dtype)[None],
                        qfrc_constraint=baseline.qfrc_constraint.astype(dtype)[None])
    corrected = _correct(engine, seed, rows, enabled)
    decoded = contact_force(engine, corrected)[0]
    wrench = np.zeros(6)
    if rows.size:
        mujoco.mj_contactForce(active, solved, 0, wrench)
        assert solved.efc_force[0] == baseline.efc_force[0]
        report = metrics.check_contact_force(active, solved, decoded, data.dtype.name,
                                             efc_force=corrected.efc_force[0, rows])
        assert report.ok, report.line()
    else:
        assert not (corrected.qfrc_constraint.any() or corrected.efc_force.any() or decoded.any()), 'released force'
        np.testing.assert_array_equal(corrected.qacc, data.qacc_smooth)
    decoded = decoded.sum(axis=0)
    slip = solved.efc_vel[1:3].copy()
    tangent = data.efc_J[0, rows[1:]]
    velocity = tangent @ data.qvel[0]
    power = solved.qvel[:-1] @ solved.qfrc_constraint[:-1]
    ratios = [
        _ratio('wrench', decoded, wrench, dtype),
        _ratio('qfrc_constraint', corrected.qfrc_constraint[0], solved.qfrc_constraint, dtype),
        _ratio('qacc', corrected.qacc[0], solved.qacc, dtype,
               abs(solved.qacc_smooth) + abs(solved.qacc - solved.qacc_smooth)),
        _ratio('slip', velocity, slip, dtype),
        _ratio('power', velocity @ decoded[1:3] if rows.size else 0., power, dtype),
    ]
    advanced = copy(solved)
    mujoco.mj_Euler(active, advanced)
    integrated = integrate_euler.run(engine, corrected)
    _fields(integrated, advanced, 'integrate_euler', ('qpos', 'qvel', 'time', 'qacc_warmstart'))
    following = copy(advanced)
    if dtype == np.float32:
        mjref.round_data_f32(following)
    mujoco.mj_fwdPosition(active, following)
    mujoco.mj_fwdVelocity(active, following)
    next_slip = following.efc_vel[1:3].copy()
    if following.ncon:
        ratios.append(_ratio('next_slip', tangent @ integrated.qvel[0], next_slip, dtype))
    return Step(source, baseline, solved, advanced, slip, next_slip, wrench, power, max(ratios))


def paired_trajectory(case, dtype, steps=6):
    """Return (off, on); each branch carries its own Euler and warm-start history."""
    model, initial = _scene(case, dtype)
    engine = loader.put_model(model).cast(dtype)
    branches = []
    for iterations in (0, 1):
        active = copy(model)
        active.opt.noslip_iterations = iterations
        state = copy(initial)
        history = []
        for index in range(steps):
            state.qfrc_applied[-1] = 1000 if case == 'release' and index == 2 else 0
            sample = _step(model, active, engine, state, dtype)
            history.append(sample)
            state = copy(sample.advanced)
        branches.append(history)
    return tuple(branches)
