# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Scripted inputs and a device-independent checker for flat batched readbacks."""
# Same-frame reference adapted from MuJoCo 4.1.0 src/engine/engine_forward.c.

import mujoco
import numpy as np

from neuron_sim.runtime import flags
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.cases.material_cone_joint_reference import _material, joint_case
from tests.support.cases.material_step_reference import ROWS, STATE, TABLE, metrics, mjref

MATERIAL = ('restitution', 'threshold', 'normal_velocity', 'restitution_target')
GROUP = ('contact_cand', 'contact_geom', 'contact_dim', 'contact_friction', 'rows', 'valid', 'active')
OUTPUTS = (*STATE, 'ncon', 'flags', 'overflow_count', 'contact_cand', 'contact_geom', 'contact_dim',
           'contact_dist', 'contact_pos', 'contact_frame', 'contact_includemargin', 'contact_solref',
           'contact_solreffriction', 'contact_solimp', 'contact_friction', *MATERIAL, 'efc_active',
           'efc_id', 'efc_type', 'efc_solref', 'efc_solimp', *('efc_' + name for name in ROWS),
           'efc_force', 'qacc', 'qfrc_constraint', 'contact_force', *('group_' + name for name in GROUP))


def trajectory(dtype=np.float32, cone='elliptic', nenv=3, *, capped=False):
    """Yield (C model, static model, inputs) for externally driven one-step samples, mean mixing."""
    model, engine, initial = joint_case(dtype, cone, capped=capped)
    schedule = ((0, 1),) if capped else ((0, 1, 2, 3), (0, 2, 3), (1,), (), (0, 1, 2, 3))
    for step, touching in enumerate(schedule):
        inputs = {name: np.repeat(getattr(initial, name), nenv, axis=0) for name in STATE}
        inputs['time'][:] = step * model.opt.timestep
        position = inputs['qpos'][:, 2::3]
        position[:] = .25
        position[:, touching] = .125 - 1 / 16384
        velocity = inputs['qvel'].reshape(nenv, -1, 3)
        velocity[..., :2] *= (-1) ** step
        velocity[..., 2] = .25 if step == 2 else -1
        if not touching:
            velocity[:] = 0
        table = np.array([[.25, .125], [.875, .25], [.5, .125], [.75, .375], [.625, 1.25]], dtype)
        table = np.tile(table[:model.ngeom], (nenv, 1, 1))
        swap = (np.arange(nenv) + step) % 2 == 1
        table[swap, 1:3] = table[swap, 2:0:-1]
        inputs['geom_material'] = table
        yield model, engine, inputs


def _collision(model, inputs, env):
    state = mujoco.MjData(model)
    for name in STATE:
        setattr(state, name, inputs[name][env])
    mujoco.mj_fwdPosition(model, state)
    if inputs['qpos'].dtype == np.float32:
        state.geom_xpos[:] = state.geom_xpos.astype(np.float32)
        state.geom_xmat[:] = state.geom_xmat.astype(np.float32)
        mujoco.mj_collision(model, state)
    return state


def _response(model, state, contact, table):
    geoms = contact.geom
    priority = model.geom_priority[geoms]
    owners = table[geoms[priority == priority.max()]].astype(float)
    coefficient, threshold = owners[:, 0].mean(), owners[:, 1].max()
    jac = np.empty((2, 3, model.nv))
    for body, matrix in zip(model.geom_bodyid[geoms], jac, strict=True):
        mujoco.mj_jac(model, state, matrix, None, contact.pos, body)
    speed = contact.frame[:3] @ (jac[1] - jac[0]) @ state.qvel
    target = -speed * coefficient if speed < -threshold else 0.
    if target > 0:
        floor = (target - speed) / model.opt.timestep
        start = contact.efc_address
        if model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL:
            edges = state.efc_aref[start:start + 2 * (contact.dim - 1)].reshape(-1, 2)
            edges += np.maximum(0, floor - edges.mean(axis=1, keepdims=True))
        else:
            state.efc_aref[start] = max(floor, state.efc_aref[start])
    return coefficient, threshold, speed, target


def reference(model, inputs, env=0, *, kept=None):
    """Independent pre-solve C state and per-pair targets; default to C order on overflow."""
    state = _collision(model, inputs, env)
    return _assemble(model, state, inputs, env, kept)


def _assemble(model, state, inputs, env, kept):
    dtype = inputs['qpos'].dtype
    if kept is None and state.ncon > 1 and model.nnumeric and model.numeric('max_contact_points').data[0] == 1:
        kept = state.contact.dist.argmin()
    if kept is not None:
        assert state.ncon == 2 and kept in (0, 1)
        depth = state.contact.dist
        if dtype == np.float64:
            assert kept == depth.argmin(), 'C tie order'
        else:
            assert depth[kept] - depth.min() <= 16 * np.finfo(np.float32).eps * abs(depth.min()), 'not deepest'
        dropped = state.contact[1 - kept]
        dropped.exclude = 1
        dropped.efc_address = -1
    mujoco.mj_makeConstraint(model, state)
    mujoco.mj_projectConstraint(model, state)
    mujoco.mj_fwdVelocity(model, state)
    mujoco.mj_fwdActuation(model, state)
    mujoco.mj_fwdAcceleration(model, state)
    material = {tuple(contact.geom): _response(model, state, contact, inputs['geom_material'][env])
                for contact in state.contact if contact.efc_address >= 0}
    if dtype == np.float32:
        mjref.round_data_f32(state)
    return state, material


def _match(model, inputs, env, got, capacity):
    state = _collision(model, inputs, env)
    records = mjref.contacts(model, state)
    dtype = inputs['qpos'].dtype
    match = metrics.match_contacts(model, [records], got, 'contact_assemble', TABLE, dtype.name, dtype,
                                   params=True, pointwise=dtype == np.float64,
                                   replay=[metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, records)])
    for report in match.results:
        assert report.ok, report.line()
    mapping = match.slot_to_mj[0]
    assert set(mapping) == set(np.flatnonzero(got['contact_cand'][0] >= 0))
    assert len(mapping) == len(set(mapping.values())) == got['ncon'][0] == min(state.ncon, capacity)
    counts = np.zeros_like(got['overflow_count'])
    counts[0, flags.counter_index('contact_overflow')] = match.dropped
    np.testing.assert_array_equal(got['overflow_count'], counts)
    assert got['flags'][0] == (1 << flags.bit('CONTACT_OVERFLOW') if match.dropped else 0)
    assert match.dropped == state.ncon - len(mapping)
    kept = next(iter(mapping.values())) if match.dropped else None
    return mapping, _assemble(model, state, inputs, env, kept)


def _rows(model, state, got, mapping, candidates, material):
    equal = np.testing.assert_array_equal
    present = got['contact_cand'] >= 0
    equal(got['group_active'], present)
    for name in ('contact_cand', 'contact_geom', 'contact_dim'):
        equal(got['group_' + name], got[name], err_msg=name)
    friction = np.zeros_like(got['contact_friction'])
    expected = np.zeros((len(present), len(MATERIAL)))
    ordered = np.full(state.nefc, -1, int)
    pyramid = model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    width = 4 if pyramid else 3
    rows = got['group_rows']
    assert rows.shape == (len(present), 10 if pyramid else 6)
    equal(got['group_valid'], np.broadcast_to(np.arange(rows.shape[1]) < width, rows.shape))
    equal(rows[:, width:], -1)
    equal(np.sort(rows[:, :width].ravel()), np.arange(len(got['efc_active'])))
    for slot, index in mapping.items():
        contact = state.contact[index]
        pair = tuple(contact.geom)
        assert contact.dim == got['contact_dim'][slot] == 3 and contact.efc_address >= 0
        candidate = got['contact_cand'][slot]
        assert candidate < len(candidates)
        equal(candidates[candidate], pair)
        equal(got['contact_geom'][slot], pair)
        expected[slot] = material[pair]
        params = _material(model, pair)
        for name, value in params.items():
            equal(got['contact_' + name][slot], value.astype(friction.dtype), err_msg='contact_' + name)
        friction[slot, :2] = params['friction'][:2]
        group = rows[slot, :width]
        compact = contact.efc_address + np.arange(width)
        equal(got['efc_id'][group], slot, err_msg='row owner')
        equal(got['efc_type'][group], state.efc_type[compact])
        ordered[compact] = group
        for name in ('solimp', 'solref'):
            values = np.tile(params[name], (width, 1))
            if name == 'solref' and not pyramid and params['solreffriction'].any():
                values[1:] = params['solreffriction']
            equal(got['efc_' + name][group], values.astype(friction.dtype), err_msg=name)
    equal(got['group_contact_friction'], friction, err_msg='group friction')
    for name, values in zip(MATERIAL, expected.T, strict=True):
        equal(got[name], values.astype(friction.dtype), err_msg=name)
    equal(np.sort(ordered), np.flatnonzero(got['efc_active']))
    equal(got['efc_force'][~got['efc_active']], 0)
    equal(got['contact_force'][~present], 0)
    return ordered


def check_frame(model, engine, inputs, output):
    """Check a batch of OUTPUTS, including ConeGroups flattened with a group_ prefix."""
    layout = make_contact_layout(engine)
    dtype = inputs['qpos'].dtype
    nenv = len(inputs['qpos'])
    for name in OUTPUTS:
        assert len(output[name]) == nenv, name
        if output[name].dtype.kind == 'f':
            assert output[name].dtype == dtype and np.isfinite(output[name]).all(), name
    ratios = []
    for env in range(nenv):
        batch = {name: output[name][env:env + 1] for name in OUTPUTS}
        mapping, (state, material) = _match(model, inputs, env, batch, layout.ncon_max)
        got = {name: value[0] for name, value in batch.items()}
        ordered = _rows(model, state, got, mapping, layout.pair_geom, material)
        expected = mjref.efc(model, state)
        testing.assert_fields({'efc_' + name: got['efc_' + name][ordered] for name in ROWS},
                              {'efc_' + name: expected[name] for name in ROWS}, 'constraint_assemble', dtype=dtype)
        forces = got['efc_force'][ordered]
        reports = metrics.check_solve(model, state, 'solve_newton@validation', TABLE, dtype.name,
                                      qacc=got['qacc'], efc_force=forces, qfrc_constraint=got['qfrc_constraint'])
        assert len(reports) == 3
        slots = sorted(mapping, key=mapping.get)
        reports.append(metrics.check_contact_force(model, state, got['contact_force'][slots], dtype.name,
                                                   efc_force=forces))
        for report in reports:
            assert report.ok, report.line()
            ratios.append(report.err / report.tol)
        mujoco.mj_fwdConstraint(model, state)
        mujoco.mj_Euler(model, state)
        testing.assert_fields(got, {name: getattr(state, name) for name in STATE}, 'integrate_euler', dtype=dtype)
    return max(ratios)
