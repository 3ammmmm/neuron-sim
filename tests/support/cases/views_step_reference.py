"""Deterministic public-view transactions and an independent unit-slider ledger."""

from dataclasses import dataclass

import numpy as np

MJCF = """
<mujoco>
  <option timestep="0.015625" gravity="0 0 0"><flag constraint="disable"/></option>
  <worldbody><body>
    <joint name="slide" type="slide" axis="1 0 0"/>
    <geom type="sphere" size="0.1" mass="1"/>
  </body></worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""
FIELDS = ("qpos", "qvel", "time", "ctrl", "qfrc_applied")


@dataclass(frozen=True)
class Write:
    env_ids: tuple[int, ...] | None
    values: dict[str, np.ndarray]


@dataclass(frozen=True)
class Step:
    count: int


@dataclass(frozen=True)
class Snapshot:
    version: int
    tick: int
    env_ids: tuple[int, ...]
    expected: dict[str, np.ndarray]
    sources: dict[str, tuple[int, ...]]
    full: bool


def transactions(nenv, dtype):
    """Yield inputs and read checkpoints. Write targets are unique, reads need not be."""
    rows = tuple(range(nenv))
    tail = nenv - 1
    adjacent = min(1, tail)
    repeated = (tail, 0, tail - adjacent, tail, adjacent, 0)
    tags = np.arange(1, nenv + 1, dtype=dtype)[:, None] / 256
    yield Write(None, dict(qpos=tags, qvel=1 + tags, time=tags[:, 0] + 2,
                           ctrl=3 + tags, qfrc_applied=-2 * tags))
    yield None
    yield Step(2)
    yield rows[::-1]
    yield repeated
    yield Step(1)
    yield repeated
    yield None
    first = tuple(dict.fromkeys((tail, 0, nenv // 2)))
    yield Write(first, dict(qvel=-4 - tags[list(first)], ctrl=5 + tags[list(first)]))
    yield repeated
    yield None
    second = tuple(dict.fromkeys((adjacent, tail - adjacent, tail)))
    yield Write(second, dict(qpos=-6 - tags[list(second)]))
    yield rows[::-1]
    yield Step(0)
    yield ()
    yield None
    yield Step(2)
    yield repeated
    yield None


def views_step_reference(nenv, dtype):
    """Resolve every read by logical environment, not by the simulator's gather/scatter."""
    state = [{} for _ in range(nenv)]
    sources = [{} for _ in range(nenv)]
    version = tick = 0
    for event in transactions(nenv, dtype):
        if isinstance(event, Write):
            version += 1
            targets = range(nenv) if event.env_ids is None else event.env_ids
            for row, env in enumerate(targets):
                for name, values in event.values.items():
                    state[env][name] = values[row].item()
                    sources[env][name] = version
            yield event
        elif isinstance(event, Step):
            for _ in range(event.count):
                tick += 1
                version += 1
                for env, values in enumerate(state):
                    values["qvel"] += (values["ctrl"] + values["qfrc_applied"]) / 64
                    values["qpos"] += values["qvel"] / 64
                    values["time"] += 1 / 64
                    sources[env].update(qpos=version, qvel=version, time=version)
            yield event
        else:
            ids = tuple(range(nenv)) if event is None else event
            expected = {}
            origins = {}
            for name in FIELDS:
                column = np.array([state[env][name] for env in ids], dtype=dtype)
                expected[name] = column if name == "time" else column[:, None]
                origins[name] = tuple(sources[env][name] for env in ids)
            yield Snapshot(version, tick, ids, expected, origins, event is None)
