"""Continuous mixed and warm-distance inputs for the PBD frame comparison."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory
from tests.pbd.core.test_pbd_step_state import FRAME, MIXED, frame, mixed, scene


@dataclass(frozen=True)
class LadderFrame:
    phase: str
    inputs: dict
    reset: np.ndarray
    entry: ports.StepState
    expected: ports.StepState

    def bind(self, previous=None):
        """Apply this load and reset to the last committed StepState or read_state snapshot."""
        plan = self.entry.plan
        if isinstance(previous, dict):
            previous = ports.StepState(plan, previous, committed=True)
        return ports.bind(plan, **self.inputs, previous=previous, reset=self.reset)


def replay(entry):
    """Replay an uncommitted entry, including its actual aligned history."""
    entry.validate()
    plan, data = entry.plan, entry.data
    inputs = {key: data[key] for key in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')}
    inputs['timestep'] = data['timestep'][0]
    inputs['families'] = {
        name: tuple(data[name + suffix] for suffix in ('_id', '_rest', '_compliance', '_valid'))
        for name in ports.FAMILIES if getattr(plan, name)
    }
    if plan.mode == 'mixed':
        result = mixed(inputs, plan)
    elif plan.mode == 'frame':
        history = None
        active = data['history_valid']
        if active.any():
            duration = data['history_timestep'][active.any(axis=1)][0]
            history = FrameHistory(duration, data['distance_id'], plan.endpoints('distance'), data['distance_rest'],
                                   data['history_compliance'], active, data['history_multiplier'])
        result = frame(inputs, plan, history)
    else:
        raise ValueError('expected mixed or frame mode')
    return ports.commit(entry, result)


def compare_frames(count, mode='mixed', dtype=np.float32):
    """Return independent input, bound entry and committed reference snapshots per step."""
    if count <= 0 or mode not in ('mixed', 'frame'):
        raise ValueError('expected positive count and mixed or frame mode')
    rows = np.arange(count)
    reverse = tuple(tuple(reversed(sweep)) for sweep in MIXED.schedule)
    closed = tuple(tuple(() for _ in sweep) for sweep in MIXED.schedule)
    schedules = (MIXED.schedule, reverse, closed, reverse, MIXED.schedule)
    frames = []
    previous = None
    for index, phase in enumerate(('active', 'switch', 'off', 'restore', 'reset')):
        plan = replace(MIXED, schedule=schedules[index]) if mode == 'mixed' else FRAME
        inputs = scene(count, dtype)
        inputs['position'][:, 0, 2] = (rows + 1) / 512
        inputs['velocity'][:, 0, 1] = 3
        inputs['velocity'][:, 2, 0] = -.125
        load = inputs['acceleration']
        load[:, 0, 0] = 8
        load[:, 1, 2] = (index + 1) / 8 + rows / 256
        load[:, 2, 1] = (-1 if index % 2 else 1) / 4
        load[:, 3, 0] = -(index + 1) / 16
        families = inputs['families']
        if mode == 'frame':
            inputs['families'] = {'distance': families['distance']}
        if phase == 'switch':
            families['distance'][3][1::2, 1] = False
            families['angle'][3][1::3] = False
            families['area'][3][2::3] = False
        if phase == 'off':
            families['distance'][3][::2, 0] = False
            families['distance'][3][1::2, 1] = False
        reset = np.zeros(count, bool)
        if phase == 'reset':
            reset[-1] = True
        entry = ports.bind(plan, **inputs, previous=previous, reset=reset)
        previous = replay(entry)
        frames.append(LadderFrame(phase, inputs, reset, entry, previous))
    return tuple(frames)
