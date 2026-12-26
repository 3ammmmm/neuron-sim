"""Checkpointable external wake events, separate from the sleep solver."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.flags import bit

OPERATOR = Operator(
    name="sleep_wake_receipt",
    summary="Stages external wake events for the sleep step and tracks which ones each committed step consumed.",
    reference=(),
    kernel=(),
    static=(),
    host=("WakeEvent", "WakeReceipt", "WakeBatch", "prepare_wake"),
    device_entry=None,
    status="reference",
    internal=False,
)

_BAD = 1 << bit('BAD_STATE')


class WakeEvent(NamedTuple):
    """A stable body anchors the target component; never use a transient island label.

    Step is absolute per environment (not episode length). Use distinct source
    IDs for independent deliveries to the same anchor in the same step.
    """

    env_id: int
    body_id: int
    step: int
    source_id: int


@dataclass(frozen=True)
class WakeReceipt:
    """Save alongside the corresponding physical state, including outstanding work."""

    pending: frozenset[WakeEvent] = frozenset()
    consumed: frozenset[WakeEvent] = frozenset()
    reset_through: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self):
        for name in ('pending', 'consumed', 'reset_through'):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        through = dict(self.reset_through)
        if len(through) != len(self.reset_through) or self.pending & self.consumed:
            raise ValueError('conflicting wake history')
        if any(event.step <= through.get(event.env_id, -1) for event in self.pending):
            raise ValueError('pending wake predates reset')


def _check_axis(values, shape):
    if values.shape != shape or values.dtype.kind not in 'iu' or np.any(values < 0):
        raise ValueError('expected nonnegative integer identities with matching axes')


@dataclass(frozen=True)
class WakeBatch:
    """Only submit wake_request once. On abort retry from receipt, not the mask."""

    wake_request: np.ndarray
    receipt: WakeReceipt
    _targets: tuple[tuple[WakeEvent, int, int], ...]
    _resets: tuple[tuple[int, int, int], ...]

    def finish(self, result, *, completed):
        """Commit with the matching sleep step output and per-row transaction success.

        Publish the returned receipt atomically with the committed rows. A wake
        on an already active body counts too; first_awake is not an acknowledgement.
        """
        completed = np.asarray(completed)
        rows = self.wake_request.shape[:1]
        if completed.shape != rows or completed.dtype != np.bool_ or result.flags.shape != rows:
            raise ValueError('expected per-environment completion and flags')
        if result.reset.shape != rows or result.reset.dtype != np.bool_:
            raise ValueError('invalid reset output')
        for field in (result.wake_request, result.wake, result.active):
            if field.shape != self.wake_request.shape or field.dtype != np.bool_:
                raise ValueError('invalid sleep output')
        good = completed & ((result.flags & _BAD) == 0) & ~result.reset & ~result.wake_request.any(axis=1)
        claimed = frozenset(event for event, row, col in self._targets
                            if good[row] and result.wake[row, col] and result.active[row, col])
        through = dict(self.receipt.reset_through)
        for row, env, step in self._resets:
            if good[row]:
                through[env] = step
        pending = frozenset(event for event in self.receipt.pending - claimed
                            if event.step > through.get(event.env_id, -1))
        return WakeReceipt(pending, self.receipt.consumed | claimed, frozenset(through.items()))


def prepare_wake(data, env_id, body_id, step, events=(), *, receipt=None):
    """Stage due external requests in current row/column order without claiming.

    OR the mask into the original sleep input. The sleep step alone propagates along
    current edges. Unselected environments, future steps and held rows stay
    pending. A committed reset cancels events through its absolute step.
    """
    if receipt is None:
        receipt = WakeReceipt()
    env_id, body_id, step = map(np.asarray, (env_id, body_id, step))
    rows = (data.nenv,)
    _check_axis(env_id, rows)
    _check_axis(body_id, data.sleeping.shape)
    _check_axis(step, rows)
    positions = {int(env): row for row, env in enumerate(env_id)}
    columns = [{int(body): col for col, body in enumerate(ids)} for ids in body_id]
    if len(positions) != data.nenv or any(len(axis) != body_id.shape[1] for axis in columns):
        raise ValueError('duplicate sleep identity')
    through = dict(receipt.reset_through)
    pending = set(receipt.pending)
    for event in events:
        if not isinstance(event, WakeEvent) or any(
            not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0 for value in event
        ):
            raise ValueError('expected nonnegative integer WakeEvent fields')
        event = WakeEvent(*map(int, event))
        if event not in receipt.consumed and event.step > through.get(event.env_id, -1):
            pending.add(event)
    request = np.zeros_like(data.sleeping)
    targets = []
    resets = []
    for env, row in positions.items():
        if int(step[row]) < through.get(env, -1):
            raise ValueError('step predates the committed reset')
        if data.reset[row] and not data.flags[row] & _BAD:
            resets.append((row, env, int(step[row])))
    for event in pending:
        row = positions.get(event.env_id)
        if row is None or event.step > int(step[row]) or data.reset[row] or data.flags[row] & _BAD:
            continue
        col = columns[row].get(event.body_id)
        if col is None or data.fixed[row, col]:
            raise ValueError('wake target must be a known dynamic body')
        request[row, col] = True
        targets.append((event, row, col))
    staged = WakeReceipt(frozenset(pending), receipt.consumed, receipt.reset_through)
    return WakeBatch(request, staged, tuple(targets), tuple(resets))
