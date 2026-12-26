"""Scalar loaded drive and two fixed limit slots, without a Sim extension."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.support import fixtures as testing
from neuron_sim.types import ConstraintType


@dataclass(frozen=True)
class Case:
    source: mujoco.MjModel
    initial: dict
    drive: dict
    actions: tuple


def pd_pgs_case(nenv=129, dtype=np.float32, iterations=3):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" timestep=".125" iterations="{iterations}"/>
      <worldbody><body><joint name="slide" type="slide" range="-.25 .25"
        solreflimit="-8 -4" solimplimit=".5 .5 .01"/><geom size=".1" mass="2"/></body></worldbody>
      <actuator><motor joint="slide" gear="-2"/></actuator></mujoco>''')
    env = np.arange(nenv)[:, None]
    side = np.where(env % 2, -1, 1).astype(dtype)
    initial = dict(qpos=side * np.where(env % 3 == 1, .0625, .1875).astype(dtype),
                   qvel=side * .125, time=np.zeros(nenv, dtype), pgs_timestep=np.zeros(nenv, dtype))
    for name, kind in [('type', np.int32), ('id', np.int32), ('direction', np.int32), ('valid', bool),
                       ('impulse', dtype)]:
        initial['pgs_' + name] = np.zeros((nenv, 2), kind)
    drive = dict(pd_kp=np.full_like(side, 16), pd_kd=np.full_like(side, 2),
                 pd_enabled=np.ones_like(side, bool), pd_selected=np.ones_like(side, bool),
                 mass_response=np.full((nenv, 1, 1), .5, dtype))
    actions = tuple(dict(pd_target_length=-side * target, pd_target_velocity=-side * (1 if target > 0 else -1) / 8,
                         qfrc_applied=side * load) for target, load in (
        (1.25, 0), (1.25, 2), (1.25, 2), (1.25, 2), (-1.25, 2), (-1.25, 0),
        (-1.25, 0), (-1.25, -2), (-1.25, -2), (1.25, -2), (1.25, 0)))
    return Case(source, initial, drive, actions)


def _restore(entry, active, kind, direction, dt):
    source = np.full(active.shape, -1, np.intp)
    seed = np.zeros_like(entry['pgs_impulse'])
    for row, sign in enumerate(direction):
        matches = (entry['pgs_valid'] & (entry['pgs_type'] == kind) & (entry['pgs_id'] == 0)
                   & (entry['pgs_direction'] == sign))
        env = np.flatnonzero(active[:, row] & matches.any(axis=1))
        old = matches[env].argmax(axis=1)
        source[env, row] = old
        seed[env, row] = np.maximum(0, entry['pgs_impulse'][env, old] * (dt / entry['pgs_timestep'][env]))
    return source, seed


def replay_frame(case, index, entry):
    """One frame from measured state/history; commands always come from the scheduled frame."""
    model, action = case.source, case.actions[index]
    pos, vel = entry['qpos'], entry['qvel']
    dtype = pos.dtype
    dt = dtype.type(model.opt.timestep)
    mass, gear = dtype.type(model.body_mass[1]), dtype.type(model.actuator_gear[0, 0])
    kp, kd = case.drive['pd_kp'], case.drive['pd_kd']
    error = action['pd_target_length'] - gear * pos
    speed = action['pd_target_velocity']
    load = action['qfrc_applied']
    predicted = vel + dt * load / mass
    free = (mass * predicted + dt * gear * (kp * error + kd * speed)) / (mass + dt * gear**2 * (kd + dt * kp))
    force = kp * (error - dt * gear * free) + kd * (speed - gear * free)
    smooth = gear * force + load
    acceleration = smooth / mass
    free = vel + dt * acceleration

    direction = np.array([1, -1], np.int32)
    distance = (pos - model.jnt_range[0].astype(dtype)) * direction.astype(dtype)
    active = distance < 0
    jac = active.astype(dtype) * direction.astype(dtype)
    kind = np.full(active.shape, ConstraintType.LIMIT_JOINT, np.int32)
    stiffness, damping = -model.jnt_solref[0].astype(dtype) / dtype.type(model.jnt_solimp[0, 1])
    aref = np.where(active, -damping * jac * vel - stiffness * distance, 0)
    target = jac * vel + dt * aref
    source, seed = _restore(entry, active, kind, direction, dt)

    def updated(impulse):
        return free + (jac * impulse).sum(axis=1, keepdims=True) / mass

    impulse = np.maximum(0, mass * (target - jac * free)) if model.opt.iterations else seed
    reaction = (jac * impulse).sum(axis=1, keepdims=True) / dt
    qacc = acceleration + reaction / mass
    qvel = vel + dt * qacc
    return dict(actuator_length=gear * pos, actuator_velocity=gear * vel, predicted_qvel=predicted,
                actuator_moment=np.full((*pos.shape, 1), gear, dtype),
                qLD=np.full_like(pos, mass), qLDiagInv=np.full_like(pos, 1 / mass),
                actuator_force=force, qfrc_actuator=gear * force, pd_last_error=error,
                pd_last_target_velocity=speed.copy(), pd_last_force=force.copy(), pd_valid=np.ones_like(pos, bool),
                qfrc_smooth=smooth, qacc_smooth=acceleration, free_qvel=free, efc_active=active,
                efc_type=kind, efc_id=np.zeros_like(kind), efc_J=jac[..., None], efc_aref=aref, target_vel=target,
                efc_frictionloss=np.zeros_like(jac),
                source=source, seed_impulse=seed, seed_qvel=updated(seed), solved_qvel=updated(impulse),
                pgs_type=np.where(active, kind, 0), pgs_id=np.zeros_like(kind), pgs_valid=active.copy(),
                pgs_direction=np.where(active, direction, 0), pgs_impulse=impulse,
                pgs_timestep=np.full_like(entry['time'], dt), qfrc_constraint=reaction, qacc=qacc,
                qacc_warmstart=qacc.copy(), qvel=qvel, qpos=pos + dt * qvel, time=entry['time'] + dt)


def continuous_reference(case):
    """Independent rollout for diagnostics, never used to reset the measured trajectory."""
    entry = case.initial
    frames = []
    for index in range(len(case.actions)):
        entry = replay_frame(case, index, entry)
        frames.append(entry)
    return frames


def _residuals(case, index, entry, actual, expected):
    """Scalar feedback and projected impulse equations both have condition number one."""
    model = case.source
    dt, mass, gear = model.opt.timestep, model.body_mass[1], model.actuator_gear[0, 0]
    kp, kd = case.drive['pd_kp'].astype(float), case.drive['pd_kd'].astype(float)
    action = case.actions[index]
    velocity = entry['qvel'].astype(float) + dt * action['qfrc_applied'].astype(float) / mass
    weight = kd + dt * kp
    rhs = kp * (action['pd_target_length'] - gear * entry['qpos'].astype(float))
    rhs += kd * action['pd_target_velocity'] - weight * gear * velocity
    yield 'actuator_force', (1 + dt * weight * gear**2 / mass) * actual['actuator_force'], rhs
    if model.opt.iterations:
        jac = expected['efc_J'][..., 0].astype(float)
        rhs = np.maximum(0, expected['target_vel'] - jac * expected['free_qvel'])
        yield 'pgs_impulse', actual['pgs_impulse'].astype(float) / mass, rhs


def check_frame(case, index, entry, actual):
    """Check a complete measured frame against a replay from its actual predecessor."""
    for name, initial in case.initial.items():
        assert entry[name].shape == initial.shape and entry[name].dtype == initial.dtype, f'frame {index} entry {name}'
    expected = replay_frame(case, index, entry)
    dtype = case.initial['qpos'].dtype
    eps = 16 * float(np.finfo(dtype).eps)
    ratios = {}
    for name, want in expected.items():
        label = f'frame {index} {name}'
        assert name in actual, label
        got = actual[name]
        assert got.shape == want.shape and got.dtype == want.dtype, label
        if want.dtype.kind != 'f' or name in ('time', 'pgs_timestep', 'pd_last_target_velocity'):
            np.testing.assert_array_equal(got, want, err_msg=label)
            continue
        ratio = np.max(abs(got.astype(float) - want) / (eps * (1 + abs(want.astype(float)))))
        assert ratio <= 1, f'{label}: {ratio=}'
        ratios[name] = float(ratio)
    for name in ('pgs_impulse', 'seed_impulse', 'qfrc_constraint'):
        np.testing.assert_array_equal(actual[name][expected[name] == 0], 0, err_msg=name)
    empty = ~expected['efc_active'].any(axis=1)
    np.testing.assert_array_equal(actual['qacc'][empty], actual['qacc_smooth'][empty], err_msg='empty qacc')
    for segment, names in (
        ('transmission', ('actuator_length', 'actuator_moment')), ('velocity', ('actuator_velocity',)),
        ('actuation', ('actuator_force', 'qfrc_actuator')), ('acceleration', ('qfrc_smooth', 'qacc_smooth')),
        ('constraint_assemble', ('efc_J', 'efc_aref', 'efc_frictionloss')),
        ('integrate_euler', ('qpos', 'qvel', 'time', 'qacc_warmstart')),
    ):
        testing.assert_fields(actual, {name: expected[name] for name in names}, segment, dtype=dtype)
    for name, left, right in _residuals(case, index, entry, actual, expected):
        ratio = np.max(abs(left - right) / (eps * (1 + abs(left) + abs(right))))
        assert ratio <= 1, f'frame {index} {name} residual: {ratio=}'
        ratios[name + '_residual'] = float(ratio)
    return ratios
