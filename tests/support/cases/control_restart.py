"""Multi-step component, not a single Sim.step registration."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.envs.joint_backend import JointBackend
from tests.envs.test_decimation_checkpoint_reference import DT, FIELDS, MODEL, decimation_reference


@dataclass(frozen=True)
class RestartCase:
    interface: type
    period: int
    cut: int
    initial: dict
    actions: np.ndarray

    @property
    def steps(self):
        return 3 * self.period + 1

    def operations(self):
        """One-based completed ticks; save and restore never advance time."""
        for tick in range(1, self.steps + 1):
            yield 'original', tick
            if tick == self.cut:
                yield 'save', tick
        yield 'restore', self.cut
        for tick in range(self.cut + 1, self.steps + 1):
            yield 'resumed', tick


def restart_cases(interface, period, nenv=7, seed=0):
    if interface not in (GymBatch, Scene, JointBackend) or period < 3 or nenv < 1:
        raise ValueError('expected a batch interface, period >= 3 and a nonempty batch')
    rows = np.random.default_rng(seed).permutation(nenv)
    initial = dict(time=(1 + rows / 8).astype(np.float32), qpos=(-rows[:, None] / 512).astype(np.float32),
                   qvel=np.full((nenv, 1), .5, np.float32), act=((rows[:, None] + 1) / 1024).astype(np.float32))
    actions = ((rows[:, None] + 1) / 1024 + np.array([1, -2, 3, -4, 5]) / 8).astype(np.float32)
    for cut in (period // 2, period - 1, period, period + 1):
        yield RestartCase(interface, period, cut, deepcopy(initial), actions.copy())


@dataclass
class Cursor:
    consumed: int
    remaining: int
    held: np.ndarray
    pending: np.ndarray


def _open(case, device):
    options = {}
    if case.interface is GymBatch:
        options = dict(fields=('qpos', 'qvel', 'time'), observation=lambda state: np.column_stack(
            (state['qpos'], state['qvel'], state['time'])))
    return case.interface(MODEL, len(case.actions), device=device, **options)


def _published(api):
    return np.column_stack((api.joint_pos, api.joint_vel, api.time))


def _advance(api, cursor, case):
    sample = cursor.remaining == 0
    if sample:
        cursor.held = cursor.pending
        cursor.consumed += 1
        cursor.remaining = case.period
        cursor.pending = case.actions[:, cursor.consumed:cursor.consumed + 1].copy()
        if isinstance(api, Scene):
            api.set_controls({'cart': cursor.held})
        elif isinstance(api, JointBackend):
            api.write_data_to_sim()
            api.set_control(cursor.pending)
    cursor.remaining -= 1
    if isinstance(api, GymBatch):
        obs, _, _, _, info = api.step(cursor.held)
        return dict(sample=sample, obs=obs[:, :2], published=obs[:, 2], elapsed=info['elapsed_steps'])
    api.step()
    if isinstance(api, Scene):
        joint = api.get_entity('cart').get_joint_state()
        return dict(sample=sample, obs=np.column_stack((joint['qpos'], joint['qvel'])),
                    published=api.sim.read('time')['time'])
    previous = _published(api)
    api.refresh()
    return dict(sample=sample, before_refresh=previous, obs=np.column_stack((api.joint_pos, api.joint_vel)),
                published=api.time)


def run_restart(case, path, device='reference'):
    """Save caller state separately from the public physical archive."""
    api = _open(case, device)
    api.sim.write(**case.initial)
    cursor = Cursor(0, 0, np.zeros_like(case.initial['act']), case.actions[:, :1].copy())
    if isinstance(api, JointBackend):
        api.refresh()
        api.set_control(cursor.pending)
    trace = []
    for op, tick in case.operations():
        event = {}
        if op == 'save':
            save_state(api.sim, path)
            saved = deepcopy(cursor)
            saved_time = trace[-1]['published'].copy()
            event['published'] = saved_time.copy()
        elif op == 'restore':
            api = _open(case, device)
            restore_state(api.sim, path)
            cursor = saved
            event['published'] = saved_time.copy()
            if isinstance(api, JointBackend):
                api.set_control(cursor.pending)
                api.refresh()
                event['published'] = api.time
        else:
            event = _advance(api, cursor, case)
        state = api.sim.read(*FIELDS)
        if isinstance(api, JointBackend):
            event.update(staged=api.ctrl, frame=_published(api))
        trace.append(dict(op=op, tick=tick, **state, **event, action_id=cursor.consumed - 1,
                          held=cursor.held.copy(), pending=cursor.pending.copy(), remaining=cursor.remaining,
                          next_tick=tick + cursor.remaining + 1, next_time=state['time'] + DT * cursor.remaining))
    return trace


def check_restart(case, trace):
    """Replay each real entry; return peak absolute drift from the independent run."""
    periods = np.full(len(case.actions), case.period, np.int64)
    reference = decimation_reference(case.initial, case.actions, periods, case.steps)
    entry = case.initial
    peak = 0.0
    for (op, tick), actual in zip(case.operations(), trace, strict=True):
        index = tick - 1
        action_id, offset = divmod(index, case.period)
        next_tick = (action_id + 1) * case.period + 1
        pending = case.actions[:, [action_id + 1]]
        if op in ('original', 'resumed'):
            step = decimation_reference(entry, case.actions[:, [action_id]], periods, 1)
            expected = {key: step[key][0] for key in FIELDS}
        else:
            if op == 'save':
                boundary = {key: entry[key].copy() for key in FIELDS}
            expected = boundary.copy()
        expected.update(op=op, tick=tick, action_id=action_id, held=expected['ctrl'], pending=pending,
                        remaining=next_tick - tick - 1, next_tick=next_tick,
                        next_time=case.initial['time'] + (next_tick - 1) * DT, published=expected['time'])
        if case.interface is JointBackend:
            expected.update(staged=pending, frame=np.column_stack([expected[key] for key in ('qpos', 'qvel', 'time')]))
        if op in ('original', 'resumed'):
            expected.update(sample=offset == 0, obs=step['obs'][0])
            if case.interface is GymBatch:
                local = tick if op == 'original' else tick - case.cut
                expected['elapsed'] = np.full_like(periods, local)
            elif case.interface is JointBackend:
                expected['before_refresh'] = np.column_stack([entry[key] for key in ('qpos', 'qvel', 'time')])
        assert actual.keys() == expected.keys(), (op, tick, actual.keys() ^ expected.keys())
        for key, value in expected.items():
            np.testing.assert_array_equal(actual[key], value, strict=True, err_msg=f'{op} {tick} {key}')
        for key in FIELDS:
            peak = max(peak, float(np.max(np.abs(actual[key] - reference[key][index]))))
        entry = actual
    return peak
