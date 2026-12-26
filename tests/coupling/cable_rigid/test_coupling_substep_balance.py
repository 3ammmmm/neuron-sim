"""Sample the last committed COM; settle forces over time and kicks at right endpoints."""

from dataclasses import dataclass, fields, replace
from itertools import pairwise

import numpy as np
import pytest

from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment.reference import pbd_rigid_attachment
from tests.support.cases.shared_rigid_exchange_reference import Body, Source, probe

TICK = 1 / 64
SOFT = ((0, 1, 4, 6, 8), (0, 4, 8), (0, 2, 4, 8), (0, 8), (0, 1, 4, 6, 8), (0, 4, 8), (0, 2, 4, 8))
RELEASE = (8, 4, 4, 8, 4, 0, 8)
FAMILIES = ('sph', 'mpm', 'fem', 'cloth', 'cable', 'pbd')
KICKS = ('mpm', 'pbd')


def _check(actual, expected):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + abs(expected))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.max(ratio, initial=0) <= 1, ratio


def _scene(family, dtype):
    def batch(value):
        return np.broadcast_to(np.asarray(value, dtype), (len(SOFT), 1, *np.shape(value))).copy()

    center = batch([1.125, 1, 1] if family == 'mpm' else [0, 0, 0])
    fixed = np.zeros((len(SOFT), 1), bool)
    fixed[-1] = True
    body = Body(center, batch([1, 0, 0, 0]), batch([0]*3), batch([0]*3), batch(.5), batch(np.eye(3)), fixed)
    gap = {'mpm': -.125, 'pbd': 1/64, 'cable': .875}.get(family, .375)
    position = center + batch([gap, 0, 0])
    if family == 'fem':
        position = position + np.vstack((np.zeros(3), np.eye(3))).astype(dtype) - .25
    elif family == 'cloth':
        position = position + np.array([[0, -.25, 0], [0, .25, -.25], [0, .25, .25]], dtype)
    elif family == 'cable':
        position = np.concatenate((center, position), axis=1)
    velocity = np.zeros_like(position)
    velocity[:, -1, 0] = -.5 if family == 'mpm' else .125
    return body, Source(family, np.zeros(3, dtype), position, velocity, ~fixed)


@dataclass
class Ledger:
    duration: np.ndarray
    impulse: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    free_steps: dict


def _subcycle(body, source, boundaries, fault=None):
    """Batch equal intervals together. A soft prediction never commits its private rigid state."""
    dtype = body.xpos.dtype
    duration = np.zeros((len(SOFT), 8), dtype)
    impulse = np.zeros((*duration.shape, 3), dtype)
    position, velocity = source.position.copy(), source.velocity.copy()
    intervals = [list(pairwise(edges)) for edges in SOFT]
    snapshots = []
    free_steps = {}
    left = 0
    for tick in range(8):
        for end in sorted({stop for row in intervals for start, stop in row if start == tick}):
            rows = np.array([env for env, row in enumerate(intervals) if (tick, end) in row])
            active = (tick < np.asarray(RELEASE)[rows])[:, None]
            local = Body(**{field.name: getattr(body, field.name)[rows] for field in fields(body)})
            nodes = replace(source, position=position[rows], velocity=velocity[rows], active=active)
            step = (end - tick) * TICK
            result = probe(local, nodes, step)
            assert result.impulse.dtype == result.source.position.dtype == result.source.velocity.dtype == dtype
            position[rows], velocity[rows] = result.source.position, result.source.velocity
            if source.family == 'cable':
                bound = rows[active[:, 0]]
                position[bound, :1], velocity[bound, :1] = body.xpos[bound], body.velocity[bound]
            for env in rows:
                free_steps[env, tick] = position[env].copy(), velocity[env].copy()
            duration[rows, tick] = step * active[:, 0]
            load = result.impulse[:, 0]
            np.testing.assert_array_equal(load[~active[:, 0]], 0)
            if source.family in KICKS:
                impulse[rows, tick if fault == 'early' else end - 1] = load
            else:
                force = load / step
                impulse[rows, tick:end] = force[:, None] * (1 if fault == 'missing_dt' else TICK)
            if fault == 'stale' and tick == 4:
                released = rows[~active[:, 0]]
                impulse[released, tick] = impulse[released, tick - 1]
        right = tick + 1
        if right not in boundaries:
            continue
        step = (right - left) * TICK
        total = impulse[:, left:right].sum(axis=1, keepdims=True)
        if fault == 'omit' and left == 0:
            total[:] = 0
        for _ in range(2 if fault == 'double' and right == 8 else 1):
            motion = maximal_free_motion.run(
                body.xpos, body.xquat, body.velocity, body.omega, body.mass, body.inertia,
                total / step, np.zeros_like(total), 0, step, fixed=body.fixed,
            )
            body = replace(body, xpos=motion.xpos, velocity=motion.velocity, omega=motion.omega, xquat=motion.xquat)
        if source.family == 'cable':
            bound = right <= np.asarray(RELEASE)
            position[bound, :1], velocity[bound, :1] = body.xpos[bound], body.velocity[bound]
        snapshots.append(body)
        left = right
    return Ledger(duration, impulse, position, velocity, free_steps), snapshots


def _exchange(family, position, velocity, center, speed, step, fixed):
    """Scalar laws for unit free masses, zero arm, rigid mass 1/2."""
    weights = np.array({'cloth': [.5, .25, .25], 'fem': [.25]*4, 'cable': [0, 1]}.get(family, [1]))
    gap = weights @ position - center
    if family == 'sph':
        scale = 315 / (64 * np.pi)
        kernel = max(0, 1 - gap**2)
        pressure = scale * kernel**3
        amount = -12 * step * gap * scale * kernel**2 * pressure / (1 + pressure)**2
    elif family == 'mpm':
        central = .75**2 * (.75 - (position[0] - 1)**2)
        amount = central * min(velocity[0] - speed, 0) if center >= 1 else 0
    elif family == 'pbd':
        amount = (gap + step * velocity[0]) / ((2 if fixed else 4) * step)
    else:
        amount = 2 * step * (gap - (.5 if family == 'cable' else 0))
    return amount, weights


def _verify(initial, source, boundaries, ledger, snapshots):
    """Independent row-wise reconstruction by intersection, without a per-tick scatter."""
    family = source.family
    assert len(snapshots) == len(boundaries) - 1
    for env, edges in enumerate(SOFT):
        fixed = initial.fixed[env, 0]
        center = float(initial.xpos[env, 0, 0])
        speed = 0.
        position = source.position[env].astype(float)
        velocity = source.velocity[env].astype(float)
        records = []
        duration = np.zeros(8)
        for index, (left, right) in enumerate(pairwise(boundaries)):
            for start, end in pairwise(edges):
                if not left <= start < right:
                    continue
                step = (end - start) * TICK
                amount = 0.
                if start < RELEASE[env]:
                    duration[start] = step
                    amount, weights = _exchange(family, position[:, 0], velocity[:, 0], center, speed, step, fixed)
                    velocity[:, 0] -= weights * amount
                position += step * velocity
                if family == 'cable' and start < RELEASE[env]:
                    position[0, 0], velocity[0, 0] = center, speed
                points, speeds = ledger.free_steps[env, start]
                _check(points, position)
                _check(speeds, velocity)
                records.append((start, end, amount))
            budget = 0.
            for start, end, amount in records:
                if family in KICKS:
                    share = int(left < end <= right)
                else:
                    share = max(0, min(right, end) - max(left, start)) / (end - start)
                budget += share * amount
            _check(ledger.impulse[env, left:right].sum(axis=0), [budget, 0, 0])
            state = snapshots[index]
            if not fixed:
                previous = snapshots[index - 1] if index else initial
                change = state.velocity[env, 0] - previous.velocity[env, 0]
                _check(.5 * change, [budget, 0, 0])
                speed += 2 * budget
                center += (right - left) * TICK * speed
            for field, expected in (('velocity', speed), ('xpos', center)):
                actual = getattr(state, field)[env, 0]
                target = getattr(initial, field)[env, 0].astype(float)
                target[0] = expected
                _check(actual, target)
                if fixed:
                    np.testing.assert_array_equal(actual, target)
            np.testing.assert_array_equal(state.omega[env], 0)
            np.testing.assert_array_equal(state.xquat[env], initial.xquat[env])
            if family == 'cable' and right <= RELEASE[env]:
                position[0, 0], velocity[0, 0] = center, speed
        np.testing.assert_array_equal(ledger.duration[env], duration)
        assert ledger.duration[env].sum() == RELEASE[env] * TICK
        for start, end, amount in records:
            _check(ledger.impulse[env, start:end].sum(axis=0), [amount, 0, 0])
            if family in KICKS:
                np.testing.assert_array_equal(ledger.impulse[env, start:end-1], 0)
        np.testing.assert_array_equal(ledger.impulse[env, RELEASE[env]:], 0)
        _check(ledger.position[env], position)
        _check(ledger.velocity[env], velocity)
        total = sum(amount for _, _, amount in records)
        _check(ledger.impulse[env].sum(axis=0), [total, 0, 0])
        if not fixed:
            _check(.5 * snapshots[-1].velocity[env, 0], [total, 0, 0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('boundaries', [(0, 8), (0, 3, 5, 8), (0, 2, 4, 6, 8)])
def test_substep_balance(family, dtype, boundaries):
    body, source = _scene(family, dtype)
    ledger, states = _subcycle(body, source, boundaries)
    _verify(body, source, boundaries, ledger, states)


@pytest.mark.parametrize('family,fault', [('cloth', 'missing_dt'), ('mpm', 'double'),
                                          ('fem', 'stale'), ('pbd', 'omit'), ('mpm', 'early')])
def test_reject_bad_settlement(family, fault):
    body, source = _scene(family, np.float32)
    boundaries = (0, 8) if fault == 'double' else (0, 3, 5, 8)
    _verify(body, source, boundaries, *_subcycle(body, source, boundaries))
    broken = _subcycle(body, source, boundaries, fault)
    with pytest.raises(AssertionError):
        _verify(body, source, boundaries, *broken)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('edges', [(0, 8), (0, 1, 4, 6, 8)])
def test_constant_endpoint_force(edges, dtype):
    body, source = _scene('cable', dtype)
    position, velocity = source.position, source.velocity
    load = np.zeros_like(position)
    load[:, 0, 0] = 2
    zero = np.zeros_like(body.xpos)
    angle = spin = center = 0.
    for start, end in pairwise(edges):
        step = (end - start) * TICK
        result = cable_rigid_coupling.run(
            position, velocity, 1, np.array([[0, 1]]), .5, 0, 0, source.position, 0, load,
            np.array([0, -1]), [0, .5, 0], body.xpos, body.xquat, body.velocity, body.omega,
            body.mass, body.inertia, zero, zero, 0, step, body_fixed=body.fixed,
        )
        np.testing.assert_array_equal(result.body_force, load[:, :1])
        np.testing.assert_array_equal(result.cable.reaction[:, :1], -load[:, :1])
        torque = -np.cos(angle)
        _check(result.body_torque[:-1, 0, 2], np.full(len(SOFT)-1, torque))
        spin += step * torque
        angle += step * spin
        speed = 4 * end * TICK
        center += step * speed
        motion = result.body
        for field, target in ((motion.xpos, [center, 0, 0]), (motion.velocity, [speed, 0, 0]),
                              (motion.omega, [0, 0, spin]), (motion.xquat, [np.cos(angle/2), 0, 0, np.sin(angle/2)])):
            _check(field[:-1, 0], np.broadcast_to(target, field[:-1, 0].shape))
        np.testing.assert_array_equal(motion.velocity[-1], 0)
        np.testing.assert_array_equal(motion.omega[-1], 0)
        position, velocity = result.cable.position, result.cable.velocity
        arm = np.array([-.5*np.sin(angle), .5*np.cos(angle), 0])
        _check(position[0, 0], [center, 0, 0] + arm)
        _check(velocity[0, 0], [speed, 0, 0] + np.cross([0, 0, spin], arm))
        body = replace(body, xpos=motion.xpos, xquat=motion.xquat, velocity=motion.velocity, omega=motion.omega)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pbd_correction_and_locked_pair(dtype):
    body, source = _scene('pbd', dtype)
    unit = np.ones_like(body.mass)
    valid = np.ones_like(body.fixed)
    mobile = (~body.fixed).astype(dtype)
    position, velocity = source.position, source.velocity * mobile[..., None]
    center, speed = body.xpos, body.velocity
    gap, drift = 1/64, .125
    for start, end in pairwise(SOFT[0]):
        step = (end - start) * TICK
        result = pbd_rigid_attachment(
            step, position, position + step * velocity, mobile, valid, center, body.xquat,
            center + step * speed, body.xquat, 2 * mobile, np.zeros_like(body.inertia), valid,
            np.array([[0]]), unit[..., None], np.array([0]), np.zeros_like(center), unit * step**2, valid, 1,
        )
        np.testing.assert_array_equal(result.no_response[:, 0], body.fixed)
        rhs = gap + step * drift
        shift = rhs / 4
        multiplier = result.multiplier[:-1, 0, 0]
        _check(-4 * multiplier, np.full(multiplier.shape, rhs))
        _check(result.translation[:-1, 0, 0, 0], np.full(multiplier.shape, 2 * shift))
        _check(result.body_velocity[:-1, 0, 0] - speed[:-1, 0, 0], np.full(multiplier.shape, 2 * shift / step))
        _check(result.velocity[:-1, 0, 0] - velocity[:-1, 0, 0], np.full(multiplier.shape, -shift / step))
        for field in (result.multiplier, result.translation, result.correction, result.velocity, result.body_velocity):
            np.testing.assert_array_equal(field[-1], 0)
        np.testing.assert_array_equal(result.position[-1], source.position[-1])
        np.testing.assert_array_equal(result.xpos[-1], body.xpos[-1])
        gap, drift = rhs - 3 * shift, drift - 3 * shift / step
        position, velocity = result.position, result.velocity
        center, speed = result.xpos, result.body_velocity
