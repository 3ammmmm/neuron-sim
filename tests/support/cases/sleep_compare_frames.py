"""Six translating bodies. Frames are one-based; replay takes a post-write snapshot."""

from typing import NamedTuple

import numpy as np

from tests.solver.sleep.test_step_sleep_behaviour import DT, PARAMS
from tests.solver.sleep.test_step_sleep_behaviour import XML as XML


class SleepFrame(NamedTuple):
    number: int
    events: dict[str, np.ndarray]
    expected: dict[str, np.ndarray]


def initial(nenv, dtype=np.float32):
    """Initial array arguments for step_sleep.enable with nbody=6, nedge=4."""
    shape = (nenv, 6)
    edges = np.array([[4, 2], [3, 5], [0, 4], [1, 3]], np.int32)
    age = (np.arange(nenv)[:, None] + np.arange(6) % 2) % 3
    age[:, 2:4] += 1
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    velocity = np.zeros((*shape, 6), dtype)
    return dict(edges=np.tile(edges, (nenv, 1, 1)), valid=np.ones((nenv, 4), bool),
                inv_mass=np.full(shape, 0.5, dtype), inv_inertia=np.tile(np.eye(3, dtype=dtype) / 4, (*shape, 1, 1)),
                xpos=np.arange(nenv * 18, dtype=dtype).reshape(*shape, 3) / 16, xquat=quat,
                qvel=velocity, qacc_warmstart=velocity.copy(), sleeping=np.zeros(shape, bool),
                flags=np.zeros(nenv, np.int32), quiet_time=age.astype(dtype) * DT)


def _events(number, nenv, dtype):
    rows = np.arange(nenv)
    force = np.zeros((nenv, 6, 6), dtype)
    request = np.zeros((nenv, 6), bool)
    target = np.where(rows % 2 == 0, 0, 5)
    pulse = rows[number == 5 + rows % 3]
    force[pulse, target[pulse], :3] = [0.5, -0.25, 0.125]
    resume = rows[number == 12 + rows % 3]
    request[resume, 5 - target[resume]] = True
    acceleration = np.zeros_like(force)
    acceleration[resume, :, 1] = 0.25
    return dict(xfrc_applied=force, wake_request=request, qacc=acceleration, reset=(number == 7) & (rows % 3 == 0))


def _components(count, edges, valid):
    groups = [{body} for body in range(count)]
    for left, right in edges[valid]:
        merged = groups[left] | groups[right]
        for body in merged:
            groups[body] = merged
    return [sorted(group) for body, group in enumerate(groups) if body == min(group)]


def replay(entry):
    """Independent one-step reference for the frame comparison's dynamic, translation-only scene."""
    asleep = entry['sleeping']
    source = entry['wake_request'] | entry['xfrc_applied'].any(axis=-1)
    wake = np.zeros_like(asleep)
    timers = np.zeros_like(entry['quiet_time'])
    labels = np.empty(asleep.shape, np.int32)
    counts = np.empty(len(asleep), np.int32)
    duration = PARAMS['sleep_duration']
    for row, reset in enumerate(entry['reset']):
        groups = _components(asleep.shape[1], entry['edges'][row], entry['valid'][row])
        counts[row] = len(groups)
        for label, bodies in enumerate(groups):
            slots = row, bodies
            labels[slots] = label
            if reset:
                continue
            old = asleep[slots]
            if source[slots].any() or old.any() != old.all():
                wake[slots] = True
            elif old.all():
                timers[slots] = duration
            elif np.linalg.norm(entry['qvel'][slots][:, :3], axis=1).max() <= PARAMS['linear_threshold']:
                timers[slots] = min(duration, entry['quiet_time'][slots].min() + DT)

    reset = entry['reset'][:, None]
    sleeping = timers >= duration
    active = ~reset & ~sleeping
    frozen = sleeping & asleep
    seed = np.where((active & ~wake)[..., None], entry['qacc_warmstart'], 0)
    acceleration = entry['qacc'].copy()
    acceleration[..., :3] += entry['inv_mass'][..., None] * entry['xfrc_applied'][..., :3]
    velocity = np.where(asleep[..., None], 0, entry['qvel']) + DT * acceleration
    velocity[~active] = 0
    position = entry['xpos'].copy()
    position[active] += DT * velocity[active, :3]
    velocity[frozen | reset] = entry['qvel'][frozen | reset]
    acceleration[~active] = 0
    acceleration[frozen] = entry['qacc_warmstart'][frozen]
    return dict(body_island=labels, nisland=counts, quiet_time=timers, sleeping=sleeping, active=active,
                first_awake=active & asleep, wake=wake, solver_seed=seed, xpos=position, xquat=entry['xquat'].copy(),
                qvel=velocity, qacc_warmstart=acceleration, flags=entry['flags'].copy(),
                **{name: np.zeros_like(entry[name]) for name in ('wake_request', 'xfrc_applied', 'reset')})


def frames(nenv, dtype=np.float32):
    """Yield complete write payloads and independent post-step port values through re-sleep."""
    state = initial(nenv, dtype)
    for number in range(1, 19):
        events = _events(number, nenv, dtype)
        expected = replay(state | events)
        state.update({name: expected[name].copy() for name in state.keys() & expected.keys()})
        yield SleepFrame(number, events, expected)
