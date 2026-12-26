"""Executor-independent unit-slider inputs and publication checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType

import numpy as np

from tests.support.cases.views_step_reference import FIELDS, MJCF

__all__ = ('MJCF', 'Operation', 'batch_views_compare_frames')
Arrays = Mapping[str, np.ndarray]


def _freeze(fields):
    return MappingProxyType({name: np.frombuffer(value.tobytes(), value.dtype).reshape(value.shape)
                             for name, value in fields.items()})


@dataclass(frozen=True)
class Operation:
    """version is the current publication after this action; source selects a saved frame.

    revision counts live edits and physical steps, tick counts physical steps only.
    transfer permits public payload exchange, not internal device operations.
    """

    kind: str
    version: int
    revision: int
    tick: int
    transfer: str = 'none'
    env_ids: tuple[int, ...] | None = None
    values: Arrays | None = None
    count: int = 0
    source: int | None = None
    joint_ids: tuple[int, ...] = (0,)
    body_ids: tuple[int, ...] = (0, 1)
    expected: Arrays | None = None


def _view(state, version, rows, joints, bodies):
    size = len(rows)
    result = dict(env_ids=np.array(rows, np.int64), joint_ids=np.array(joints, np.int64),
                  body_ids=np.array(bodies, np.int64), frame=np.full(size, version, np.int64),
                  generation=np.zeros(size, np.int64), ready=np.ones(size, bool), committed=np.ones(size, bool),
                  time=state['time'][list(rows)])
    for name, body_field, width, axis in (('qpos', 'xpos', 3, 0), ('qvel', 'cvel', 6, 3)):
        column = state[name][list(rows)]
        result[name] = np.broadcast_to(column[:, None, :], (size, len(joints), int(bool(size and joints))))
        spatial = np.zeros((size, len(bodies), width), column.dtype)
        spatial[:, :, axis] = column * np.array(bodies, column.dtype)
        result[body_field] = spatial
    return _freeze(result)


def batch_views_compare_frames(nenv, dtype=np.float32):
    """Yield init (Sim.write then enable), edits, boundaries and explicit reads.

    write/reset target Sim; commit targets views.write. save retains views.snapshot
    keyed by version. view reads that handle if source is set, otherwise a fresh
    snapshot, with slot_ids=(). read requests FIELDS from live Sim state.
    """
    if isinstance(nenv, bool) or not isinstance(nenv, Integral) or nenv < 1:
        raise ValueError('expected a positive environment count')
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('expected float32 or float64')
    rows = tuple(range(nenv))
    tail = nenv - 1
    first = tuple(dict.fromkeys((tail, 0)))
    second = tuple(dict.fromkeys((nenv // 2, tail)))
    order = (tail, 0, nenv // 2, tail, min(1, tail))
    tags = np.arange(1, nenv + 1, dtype=dtype)[:, None] / 256
    live = dict(qpos=tags.copy(), qvel=1 + tags, time=2 + tags[:, 0], ctrl=3 + tags, qfrc_applied=-2 * tags)
    published = _freeze(live)
    saved = {}
    version = revision = tick = 0

    def action(kind, **kwargs):
        return Operation(kind, version, revision, tick, **kwargs)

    def edit(kind, ids, **fields):
        nonlocal revision, published, version
        if kind == 'reset':
            for column in live.values():
                column[list(ids)] = 0
        for name, values in fields.items():
            live[name][list(ids)] = values
        revision += 1
        if kind == 'commit':
            version += 1
            published = _freeze(live)
        return action(kind, env_ids=ids, values=_freeze(fields), transfer='h2d')

    def step(count):
        nonlocal tick, revision, version, published
        for _ in range(count):
            live['qvel'] += (live['ctrl'] + live['qfrc_applied']) / 64
            live['qpos'] += live['qvel'] / 64
            live['time'] += 1 / 64
            tick += 1
            revision += 1
            version += 1
            published = _freeze(live)
        return action('step', count=count)

    def read(ids=rows):
        expected = _freeze({name: live[name][list(ids)] for name in FIELDS})
        return action('read', env_ids=ids, expected=expected, transfer='d2h' if ids else 'none')

    def save():
        saved[version] = published
        return action('save')

    def view(ids=rows, *, source=None, joints=(0,), bodies=(0, 1)):
        state = published if source is None else saved[source]
        expected = _view(state, version if source is None else source, ids, joints, bodies)
        return action('view', env_ids=ids, source=source, joint_ids=joints, body_ids=bodies,
                      expected=expected, transfer='d2h' if ids else 'none')

    yield action('init', values=published, transfer='h2d')
    initial = version
    yield save()
    yield view()
    yield edit('write', first, qpos=-4 - tags[list(first)], qvel=2 * tags[list(first)])
    yield edit('write', second, qpos=5 + tags[list(second)], ctrl=-1 - tags[list(second)])
    yield read()
    yield view()
    yield step(0)
    yield view(order)
    version += 1
    published = _freeze(live)
    yield action('publish')
    edited = version
    yield save()
    yield view()
    yield view(order, joints=(0, 0), bodies=(1, 0, 1))
    yield view(order[::-1], joints=(0, 0), bodies=(0, 1, 1))
    yield view(())
    yield read(())
    yield view(order, joints=(), bodies=())
    yield step(2)
    yield view(rows[::-1])
    yield view(order, source=initial)
    yield edit('write', second, qvel=-2 - tags[list(second)])
    yield read(order)
    yield view(order)
    yield edit('commit', first, qfrc_applied=1 + tags[list(first)], qpos=3 - tags[list(first)])
    yield read()
    yield view()
    before_reset = version
    yield save()
    yield edit('reset', (tail,), qpos=tags[[tail]] - 1)
    yield read()
    yield view()
    yield step(1)
    yield read()
    yield view()
    for source in (initial, edited, before_reset):
        yield view(rows[::-1], source=source, bodies=(1, 0))
