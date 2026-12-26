"""Sleep support save and restore, and a five-body sleep scene checked against closed-form motion and islands."""

from io import BytesIO
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np

from neuron_sim.solver.sleep.sleep_commit.reference import SleepState
from tests.support.cases.sleep_step_reference import sleep_step


class SleepSupport(NamedTuple):
    """Environment-major state. Endpoints are stable IDs, not array slots.

    Body and support IDs are unique within their respective environment axes.
    Edges pair dynamic bodies; attachments pair a support and a dynamic body.
    Support poses have a previous/current axis before xyz or wxyz.
    """

    env_id: np.ndarray
    body_id: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    qvel: np.ndarray
    qacc_warmstart: np.ndarray
    sleeping: np.ndarray
    quiet_time: np.ndarray
    support_id: np.ndarray
    support_xpos: np.ndarray
    support_xquat: np.ndarray
    edges: np.ndarray
    valid: np.ndarray
    attachments: np.ndarray
    local_anchor: np.ndarray
    enabled: np.ndarray

    @property
    def state(self):
        return SleepState(self.xpos, self.xquat, self.qvel, self.qacc_warmstart, self.sleeping)


def _slots(ids, keys):
    lookup = {key: slot for slot, key in enumerate(ids)}
    try:
        return np.array([lookup[key] for key in keys], dtype=np.intp)
    except KeyError as error:
        raise ValueError('unknown sleep identity') from error


def _validate(record):
    if not all(isinstance(field, np.ndarray) for field in record) or record.env_id.ndim != 1:
        raise ValueError('expected arrays with a vector of environment IDs')
    nenv = len(record.env_id)
    for axis in (record.env_id[None], record.body_id, record.support_id):
        if axis.ndim != 2 or axis.dtype.kind != 'i' or np.any(axis < 0):
            raise ValueError('expected nonnegative signed IDs')
        if any(len(set(row)) != len(row) for row in axis):
            raise ValueError('duplicate sleep identity')
    for axis in (record.body_id, record.support_id, record.valid, record.enabled):
        if axis.ndim != 2 or len(axis) != nenv:
            raise ValueError('expected environment-major axes')
    bodies = record.body_id.shape
    poses = (*record.support_id.shape, 2)
    dtype = record.quiet_time.dtype
    if dtype not in (np.float32, np.float64) or np.any(record.quiet_time < 0):
        raise ValueError('invalid quiet time')
    for field, shape in ((record.quiet_time, bodies), (record.xpos, (*bodies, 3)), (record.xquat, (*bodies, 4)),
                         (record.qvel, (*bodies, 6)), (record.qacc_warmstart, (*bodies, 6)),
                         (record.support_xpos, (*poses, 3)), (record.support_xquat, (*poses, 4)),
                         (record.local_anchor, (*record.enabled.shape, 2, 3))):
        if field.shape != shape or field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError('invalid sleep state array')
    if record.sleeping.shape != bodies or record.sleeping.dtype != np.bool_:
        raise ValueError('invalid sleeping mask')
    endpoints = []
    for pairs, mask, left in ((record.edges, record.valid, record.body_id),
                              (record.attachments, record.enabled, record.support_id)):
        if pairs.shape != (*mask.shape, 2) or pairs.dtype.kind != 'i' or mask.dtype != np.bool_:
            raise ValueError('invalid connection arrays')
        slots = np.full(pairs.shape, -1, np.intp)
        for env, live in enumerate(mask):
            slots[env, live, 0] = _slots(left[env], pairs[env, live, 0])
            slots[env, live, 1] = _slots(record.body_id[env], pairs[env, live, 1])
        endpoints.append(slots)
    return endpoints


def save_sleep_support(record: SleepSupport) -> bytes:
    """Snapshot both support frames and the live graph without component labels."""
    _validate(record)
    stream = BytesIO()
    np.savez(stream, version=1, **record._asdict())
    return stream.getvalue()


def restore_sleep_support(archive: bytes, current: SleepSupport, *, selected=None) -> SleepSupport:
    """Restore selected destination rows by ID; connection slots follow the archive."""
    _validate(current)
    try:
        data = np.load(BytesIO(archive), allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError('expected NPZ')
        with data:
            if (sorted(data.files) != sorted(('version', *SleepSupport._fields))
                    or not np.array_equal(data['version'], 1)):
                raise ValueError('incompatible sleep schema')
            saved = SleepSupport(*(data[name] for name in SleepSupport._fields))
    except (BadZipFile, EOFError) as error:
        raise ValueError('corrupt sleep archive') from error
    _validate(saved)
    if any(old.shape[1:] != new.shape[1:] or old.dtype != new.dtype
           for old, new in zip(saved, current, strict=True)):
        raise ValueError('incompatible sleep layout')
    selected = np.ones(current.env_id.shape, bool) if selected is None else np.asarray(selected)
    if selected.shape != current.env_id.shape or selected.dtype != np.bool_:
        raise ValueError('expected boolean destination selection')
    result = SleepSupport(*(field.copy() for field in current))
    sources = _slots(saved.env_id, current.env_id[selected])
    for dst, src in zip(np.flatnonzero(selected), sources, strict=True):
        bodies = _slots(saved.body_id[src], current.body_id[dst])
        supports = _slots(saved.support_id[src], current.support_id[dst])
        for name in (*SleepState._fields, 'quiet_time'):
            getattr(result, name)[dst] = getattr(saved, name)[src, bodies]
        for name in ('support_xpos', 'support_xquat'):
            getattr(result, name)[dst] = getattr(saved, name)[src, supports]
        for name in ('edges', 'valid', 'attachments', 'local_anchor', 'enabled'):
            getattr(result, name)[dst] = getattr(saved, name)[src]
    return result


DT = 1 / 8
DURATION = 7 / 16
BODY = np.array([11, 23, 37, 41, 59])
LINKS = BODY[[[0, 2], [1, 3], [2, 4], [3, 4]]]


def _scene(nenv, dtype):
    rows = np.arange(nenv)
    shape = (nenv, len(BODY))
    xpos = np.arange(nenv * 15, dtype=dtype).reshape(*shape, 3) / 16
    xquat = np.zeros((*shape, 4), dtype)
    xquat[..., 0] = 1
    qvel = np.zeros((*shape, 6), dtype)
    qvel[..., 2] = 1 / 32
    early = (rows[:, None] % 2 == 0) & (np.arange(5) % 2 == 0)
    return SleepSupport(
        101 + 7 * rows, np.broadcast_to(BODY, shape), xpos, xquat, qvel, np.zeros_like(qvel),
        np.zeros(shape, bool), early.astype(dtype) * DT, np.empty((nenv, 0), int),
        np.empty((nenv, 0, 2, 3), dtype), np.empty((nenv, 0, 2, 4), dtype),
        np.broadcast_to(LINKS, (nenv, 4, 2)), np.tile([True, True, True, False], (nenv, 1)),
        np.empty((nenv, 0, 2), int), np.empty((nenv, 0, 2, 3), dtype), np.empty((nenv, 0), bool))


def _restart(record):
    nenv = len(record.env_id)
    dst = _scene(nenv, record.xpos.dtype)
    dst = dst._replace(env_id=dst.env_id[::-1], body_id=dst.body_id[:, [3, 4, 2, 0, 1]],
                       xpos=-dst.xpos, xquat=dst.xquat[..., ::-1], qvel=-dst.qvel,
                       qacc_warmstart=np.full_like(dst.qvel, -1), edges=dst.edges[:, ::-1], valid=~dst.valid)
    restored = restore_sleep_support(save_sleep_support(record), dst)
    for name in record._fields:
        expected = getattr(record, name)[::-1]
        if name in (*record.state._fields, 'quiet_time', 'body_id'):
            expected = expected[:, [3, 4, 2, 0, 1]]
        np.testing.assert_array_equal(getattr(restored, name), expected, strict=True, err_msg=name)
    return restored


def _advance(record, step):
    valid = record.valid.copy()
    if step == 5:
        valid[:, 2:] = [False, True]
    if step == 8:
        valid[:, 2] = True
    rows = (record.env_id - 101) // 7
    load = np.zeros_like(record.qvel)
    if step == 6:
        target = BODY[rows % 3]
        hit = (rows % 3 != 2) & (rows % 5 != 4)
        load[hit[:, None] & (record.body_id == target[:, None]), 0] = 8
    if step == 9:
        load[(rows[:, None] % 5 != 4) & (record.body_id == BODY[4]), 1] = -4
    edges = (record.edges[..., None] == record.body_id[:, None, None, :]).argmax(axis=-1)
    frame = sleep_step(record.state, record.quiet_time, edges, valid, load,
                       np.full_like(record.quiet_time, 0.5),
                       np.broadcast_to(np.eye(3, dtype=load.dtype), (*record.sleeping.shape, 3, 3)),
                       dt=DT, sleep_duration=DURATION, linear_threshold=1 / 16, angular_threshold=1 / 8)
    return record._replace(**frame.state._asdict(), quiet_time=frame.quiet_time, valid=valid), frame


def _check(initial, record, frame, step):
    rows = np.arange(len(initial.env_id))[:, None]
    bodies = np.arange(5)
    order = np.argsort(record.env_id)
    index = (order[:, None], np.argsort(record.body_id[order], axis=1))
    group = bodies % 2 if step < 5 else np.array([0, 1, 0, 1, 1])
    if step >= 8:
        group = np.zeros(5, int)
    labels = frame.body_island[index]
    membership = group[:, None] == group
    np.testing.assert_array_equal(labels[:, :, None] == labels[:, None, :],
                                  np.broadcast_to(membership, (*labels.shape, 5)))
    enabled = rows % 5 != 4
    pulse = enabled & (rows % 3 != 2)
    hit = pulse & (bodies == rows % 3)
    peers = pulse & (np.array([0, 1, 0, 1, 1]) == rows % 3)
    later = enabled & (bodies == 4)
    first = np.where(peers, 6, np.where(pulse, 8, np.where(enabled, 9, -1)))
    wake = (peers & (step == 6)) | (pulse & (step == 8)) | (enabled & (step == 9))
    sleep_at = 4 - ((rows % 2 == 0) & (bodies % 2 == 0)).astype(int)
    quiet = np.minimum((step + 4 - sleep_at) * DT, DURATION)
    quiet[(first > 0) & (step >= first)] = 0
    velocity = np.zeros_like(initial.qvel)
    velocity[..., 2] = (step < sleep_at) / 32
    velocity[hit, 0] = 0.5 if step >= 6 else 0
    velocity[later, 1] = -0.25 if step >= 9 else 0
    position = initial.xpos.copy()
    position[..., 2] += np.minimum(step, sleep_at - 1) * DT / 32
    position[hit, 0] += max(0, step - 5) * DT * 0.5
    position[later, 1] -= max(0, step - 8) * DT * 0.25
    warm = np.zeros_like(velocity)
    warm[hit, 0] = 4 if step == 6 else 0
    warm[later, 1] = -2 if step == 9 else 0
    seed = np.zeros_like(velocity)
    seed[hit, 0] = 4 if step == 7 else 0
    seed[later, 1] = -2 if step == 10 else 0
    expected = dict(quiet_time=quiet.astype(position.dtype), active=quiet < DURATION,
                    source=(hit & (step == 6)) | (later & (step == 9)),
                    wake=np.broadcast_to(wake, quiet.shape), first_awake=first == step, seed=seed)
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(frame, name)[index], value, strict=True, err_msg=f'{step}: {name}')
    for name, value in dict(sleeping=quiet == DURATION, xpos=position, xquat=initial.xquat,
                            qvel=velocity, qacc_warmstart=warm).items():
        np.testing.assert_array_equal(getattr(record, name)[index], value, strict=True, err_msg=f'{step}: {name}')
    np.testing.assert_array_equal(frame.flags, np.zeros(len(rows), np.int32), strict=True)
