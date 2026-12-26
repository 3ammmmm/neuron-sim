"""Per-environment control ledger for the unit-mass Euler slide."""

from dataclasses import dataclass, fields
from itertools import zip_longest

import numpy as np

from tests.support.cases.decimation_terminal_reference import DT

LIMIT = 5
STEPS = 9


@dataclass(frozen=True)
class ControlEvent:
    kind: str
    env: int
    tick: int
    episode: int
    cycle: int
    completed: int
    ctrl: float
    time: float
    obs: tuple = ()
    terminated: bool = False
    truncated: bool = False


def crossing(env, episode):
    if episode == 0:
        return (1, 2, 3, LIMIT, 10, 2, 10)[env % 7]
    return 3 if episode == 1 and env % 7 == 1 else 10


def origin(env, episode):
    return (0.5 - crossing(env, episode)) * DT - (env + 7 * episode) / 4096


def _expected(env, period, actions, steps):
    """Index by episode age, using the closed-form weighted impulse sum."""
    episode = start = base = 0
    while start <= steps:
        deadline = crossing(env, episode)
        length = min(deadline, LIMIT)
        initial = origin(env, episode)
        yield ControlEvent('first', env, start, episode, base, 0, 0, 0, (initial, 1))
        for age in range(1, length + 1):
            tick = start + age
            if tick > steps:
                return
            index, offset = divmod(age - 1, period)
            cycle = base + index
            ctrl = actions[cycle]
            if not offset:
                yield ControlEvent('sample', env, tick, episode, cycle, 0, ctrl, (age - 1) * DT)
            forces = actions[base + np.arange(age) // period].astype(np.float64)
            position = initial + age * DT + DT**2 * (forces @ np.arange(age, 0, -1))
            obs = (position, 1 + DT * forces.sum())
            args = (env, tick, episode, cycle, offset + 1, ctrl, age * DT, obs, age == deadline, age == LIMIT)
            yield ControlEvent('advance', *args)
            if age == length:
                yield ControlEvent('final', *args)
        start += length
        base += (length + period - 1) // period
        episode += 1


def verify_control_events(events, periods, actions, steps=STEPS):
    """Allow interleaving across logical IDs, never within one ID."""
    streams = [[] for _ in periods]
    for event in events:
        assert 0 <= event.env < len(streams), event
        streams[event.env].append(event)
    for env, stream in enumerate(streams):
        reference = _expected(env, periods[env], actions[env], steps)
        for actual, expected in zip_longest(stream, reference):
            assert actual is not None and expected is not None, (actual, expected)
            for field in fields(ControlEvent):
                name = field.name
                assert getattr(actual, name) == getattr(expected, name), (
                    f'env {env} tick {expected.tick} expected {expected.kind} {name}', actual, expected
                )
