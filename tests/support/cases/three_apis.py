"""Shared unit-slide inputs and a lockstep observation ledger."""

from dataclasses import dataclass

import numpy as np

from tests.support.cases.decimation_terminal_reference import DT, MODEL, Frame, restart

APIS = ('gym', 'scene', 'backend')
SOURCE = MODEL


@dataclass(frozen=True)
class Event:
    tick: int
    phase: str
    env_ids: np.ndarray
    sample: np.ndarray
    count: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    reset: np.ndarray
    frame: Frame
    previous: Frame | None

    def rows(self, env_ids):
        """Map a full API row layout to canonical input rows."""
        ids = np.asarray(env_ids)
        if ids.dtype.kind not in 'iu' or ids.shape != self.env_ids.shape or not np.array_equal(
            np.sort(ids), self.env_ids
        ):
            raise ValueError('expected a permutation of env_ids')
        return np.searchsorted(self.env_ids, ids)

    def expected(self, api, env_ids):
        """Live control/time plus observations in the caller's row order."""
        rows = self.rows(env_ids)
        frame = self.frame
        fields = dict(ctrl=frame.ctrl, time=frame.time)
        if self.phase == 'step':
            fields.update(sample=self.sample, count=self.count, terminated=self.terminated, truncated=self.truncated)
        else:
            fields.update(reset=self.reset)
        if api == 'gym':
            fields.update(obs=np.column_stack((frame.qpos, frame.qvel)), elapsed_steps=frame.elapsed)
        elif api == 'scene':
            fields.update(qpos=frame.qpos, qvel=frame.qvel)
        elif api == 'backend':
            fields.update(joint_pos=frame.qpos, joint_vel=frame.qvel, published_time=frame.time)
            if self.previous is not None:
                fields.update(old_pos=self.previous.qpos, old_vel=self.previous.qvel, old_time=self.previous.time)
        else:
            raise ValueError(api)
        return {name: value[rows] for name, value in fields.items()}


class Scenario:
    """Dyadic inputs for 1..129 slides. None disables the episode time limit."""

    def __init__(self, nenv, decimation, max_episode_steps=None, *, seed=0, crossings=True):
        if not 1 <= nenv <= 129 or not 1 <= decimation <= 5:
            raise ValueError('expected 1..129 environments and decimation 1..5')
        if max_episode_steps is not None and max_episode_steps < 1:
            raise ValueError('expected a positive episode limit')
        self.decimation = decimation
        self.max_episode_steps = max_episode_steps
        self.ticks = 3 * decimation + 1
        self.env_ids = np.arange(nenv, dtype=np.int64) * 17 + 101
        logical = np.random.default_rng(seed).permutation(nenv)
        deadline = np.choose(logical % 4, [1, (decimation + 1) // 2, decimation, -1])
        if not crossings:
            deadline.fill(-1)
        start = np.where(deadline > 0, (0.5 - deadline) * DT, -3)
        self.qpos = start[:, None].astype(np.float32)
        self.restart = restart(logical)
        levels = np.resize([0, -1, 1, -2, 2], self.ticks)
        self.actions = ((logical[:, None] + 1) / 512 + levels).astype(np.float32)
        for array in (self.env_ids, self.qpos, self.restart, self.actions):
            array.flags.writeable = False

    def events(self):
        """Yield initial reset, then one advance and optional reset per global tick."""
        rows = np.arange(len(self.env_ids))
        zeros = np.zeros_like(self.env_ids)
        off = np.zeros_like(zeros, dtype=bool)
        last_reset = zeros.copy()
        consumed = zeros.copy()
        position = self.qpos.astype(np.float64)
        velocity = np.ones_like(position)
        frame = Frame(self.qpos.copy(), velocity.astype(np.float32), np.zeros_like(self.qpos), zeros)
        yield Event(0, 'reset', self.env_ids, off, zeros, off, off, ~off, frame, None)
        for tick in range(1, self.ticks + 1):
            elapsed = tick - last_reset
            period, offset = np.divmod(elapsed - 1, self.decimation)
            count = consumed + period + 1
            ctrl = self.actions[rows, count - 1, None]
            velocity += DT * ctrl
            position += DT * velocity
            advanced = Frame(position.astype(np.float32), velocity.astype(np.float32), ctrl, elapsed)
            terminated = position[:, 0] > 0
            truncated = off if self.max_episode_steps is None else elapsed >= self.max_episode_steps
            yield Event(tick, 'step', self.env_ids, offset == 0, count, terminated, truncated, off, advanced, frame)
            frame = advanced
            done = terminated | truncated
            if done.any():
                consumed[done] = count[done]
                last_reset[done] = tick
                position[done] = self.restart[done]
                velocity[done] = 0
                frame = Frame(position.astype(np.float32), velocity.astype(np.float32),
                              np.where(done[:, None], 0, ctrl), np.where(done, 0, elapsed))
                yield Event(tick, 'reset', self.env_ids, off, count, off, off, done, frame, advanced)


class Ledger:
    """Consume each API exactly once per event; never advance on a failed check."""

    def __init__(self, scenario):
        self._events = scenario.events()
        self._current = next(self._events)
        self._seen = set()

    def consume(self, api, tick, phase, env_ids, **actual):
        event = self._current
        if event is None or (tick, phase) != (event.tick, event.phase):
            raise AssertionError(f'{api}: unexpected event {tick} {phase}')
        if api in self._seen:
            raise AssertionError(f'{api}: duplicate {tick} {phase}')
        expected = event.expected(api, env_ids)
        if actual.keys() != expected.keys():
            raise AssertionError(f'{api}: wrong fields {actual.keys() ^ expected.keys()}')
        for name, target in expected.items():
            np.testing.assert_array_equal(actual[name], target, strict=True, err_msg=f'{api} {tick} {phase} {name}')
        self._seen.add(api)
        if len(self._seen) == len(APIS):
            self._current = next(self._events, None)
            self._seen.clear()

    def finish(self):
        if self._current is not None:
            missing = set(APIS) - self._seen
            raise AssertionError(f'incomplete {self._current.tick} {self._current.phase}: {missing}')
