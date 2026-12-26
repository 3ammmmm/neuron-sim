"""Multi-step component, not a single Sim.step comparison case.

Use initial(), then step_inputs() with the last checked result, and
check_step() against reference(inputs). Rows are lower, upper, normal 0,
normal 1. source is the object/candidate, previous is a prior row address.
The planar unit-inertia scene and assembled kicks follow solver_transition_reference;
TGS uses uncapped limits with beta=1. Only PGS exports a reusable row cache.
"""

import numpy as np

from tests.support.cases.solver_transition_reference import ARMS, DT, FRAMES, SUBSTEPS

SCHEDULES = ('PPPPPP', 'TTTTTT', 'PPTTTT', 'TTPPPP', 'PTPTPT', 'TPTPTP', 'PPTTTP', 'TTPPPT')


def initial(nenv, dtype=np.float32):
    scale = 1 + np.arange(nenv, dtype=dtype) / 256
    qpos = np.zeros((nenv, 8), dtype)
    qvel = np.zeros((nenv, 7), dtype)
    qpos[:, 1], qpos[:, 3], qpos[:, 7] = scale / 8, 1, -scale / 16
    qvel[:, 5] = scale / 8
    return dict(qpos=qpos, qvel=qvel, time=np.arange(nenv, dtype=dtype) / 8,
                history_id=np.full((nenv, 4), -1, np.int32), history_impulse=np.zeros((nenv, 4), dtype))


def step_inputs(schedule, index, last):
    """Snapshot the committed state separately from the free velocity and live rows."""
    candidates, side = FRAMES[index]
    solver = schedule[index]
    if solver not in ('P', 'T'):
        raise ValueError('expected P or T')
    state = {name: last[name].copy() for name in ('qpos', 'qvel', 'time', 'history_id', 'history_impulse')}
    nenv, dtype = len(state['time']), state['qvel'].dtype
    scale = 1 + np.arange(nenv, dtype=dtype) / 256
    delta = np.zeros_like(state['qvel'])
    delta[:, 1], delta[:, 5], delta[:, 6] = -scale * (16 + index) / 16, scale / 16, -side * scale / 2
    source = np.full((nenv, 4), -1, np.int32)
    source[:, 2:] = candidates
    if side:
        source[:, int(side < 0)] = 1
    valid = source[:, 2:] >= 0
    arm = np.where(valid, np.asarray(ARMS, dtype=dtype)[source[:, 2:]], 0)
    gap = np.where(valid, -1 / 256, 0).astype(dtype)
    return dict(**state, solver=solver, source=source, side=side, delta_qvel=delta,
                arm=arm, gap=gap, penetration=1 / 64, target_vel=.125,
                timestep=DT, substeps=SUBSTEPS if solver == 'T' else 1, iterations=2, restitution=.25)


def _inherit(inputs):
    source = inputs['source']
    previous = np.full_like(source, -1)
    seed = np.zeros_like(inputs['history_impulse'])
    if inputs['solver'] == 'P':
        for row in range(4):
            for old in ([row] if row < 2 else [2, 3]):
                match = (source[:, row] >= 0) & (source[:, row] == inputs['history_id'][:, old])
                previous[match, row] = old
                seed[match, row] = inputs['history_impulse'][match, old]
    return previous, seed


def reference(inputs):
    """Float64 row-space replay of one actual entry; never read the measured exit."""
    temporal = inputs['solver'] == 'T'
    previous, seed = _inherit(inputs)
    source = inputs['source']
    side = inputs['side']
    valid = source[:, 2:] >= 0
    arms = inputs['arm'].astype(float)
    qpos = inputs['qpos'].astype(float)
    free = inputs['qvel'] + inputs['delta_qvel']
    qvel = free.astype(float)
    height = qpos[:, 1].copy()
    turn = np.zeros(len(height))
    closed = np.zeros_like(valid)
    steps = inputs['substeps']
    duration = inputs['timestep'] / steps
    speed, spin, rate = qvel[:, 1], qvel[:, 5], qvel[:, 6]
    target_rate = inputs['penetration'] / duration if temporal else inputs['target_vel']
    load = np.maximum(0, target_rate - side * rate) * bool(side)
    rate += side * load
    for _ in range(steps):
        lever = arms * np.cos(turn[:, None])
        incoming = speed[:, None] + lever * spin[:, None]
        target = np.zeros_like(incoming)
        if temporal:
            gap = (qpos[:, 1] - height)[:, None] + arms * np.sin(turn[:, None]) + inputs['gap']
            target = -gap / duration
            impact = valid & ~closed & (incoming < 0) & (incoming <= target)
            target[impact] = np.maximum(target[impact], -inputs['restitution'] * incoming[impact])
            closed |= impact
        impulse = seed[:, 2:].astype(float)
        cross = 1 + lever[:, 0] * lever[:, 1]
        for _ in range(inputs['iterations']):
            for slot in (0, 1):
                rhs = target[:, slot] - incoming[:, slot] - cross * impulse[:, 1 - slot]
                impulse[:, slot] = np.where(valid[:, slot], np.maximum(0, rhs / (1 + lever[:, slot]**2)), 0)
        speed += impulse.sum(axis=1)
        spin += (lever * impulse).sum(axis=1)
        qpos[:, 1] += duration * speed
        qpos[:, 7] += duration * rate
        turn += duration * spin
    angle = np.arctan2(qpos[:, 6], qpos[:, 3]) + turn / 2
    qpos[:, 3], qpos[:, 6] = np.cos(angle), np.sin(angle)
    history = np.zeros_like(source, dtype=float)
    if not temporal:
        history[:, int(side < 0)] = load
        history[:, 2:] = impulse
    clock = inputs['time'][:, None] + np.arange(steps + 1, dtype=free.dtype) * duration
    return dict(entry_qpos=inputs['qpos'].copy(), free_qvel=free, source=source.copy(), previous=previous,
                seed=seed, history_id=np.full_like(source, -1) if temporal else source.copy(),
                history_impulse=history, integrated=temporal, clock=clock, time=clock[:, -1].copy(),
                qpos=qpos, qvel=qvel)


def check_step(inputs, actual):
    """Check common boundary quantities, not the solvers' internal sweep traces."""
    expected = reference(inputs)
    dtype = inputs['qvel'].dtype
    peak = 0.
    for name, value in expected.items():
        assert name in actual, name
        observed = actual[name]
        if name not in ('qpos', 'qvel', 'history_impulse'):
            np.testing.assert_array_equal(observed, value, strict=True, err_msg=name)
            continue
        assert observed.shape == value.shape and observed.dtype == dtype, name
        assert np.isfinite(observed).all(), name
        fixed = value == 0 if name == 'history_impulse' else np.zeros_like(value, bool)
        if name == 'qpos':
            fixed[:, [0, 2, 4, 5]] = True
        elif name == 'qvel':
            fixed[:, [0, 2, 3, 4]] = True
            fixed[~(expected['source'] >= 0).any(axis=1)] = True
        np.testing.assert_array_equal(observed[fixed], value[fixed], err_msg=name)
        ratio = np.max(np.abs(observed.astype(float) - value) / (16 * np.finfo(dtype).eps * (1 + np.abs(value))))
        assert ratio <= 1, (name, ratio)
        peak = max(peak, ratio)
    return peak
