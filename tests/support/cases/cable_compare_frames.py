"""Public cable inputs and same-entry reference replay, one commit at a time."""

from typing import NamedTuple

import numpy as np

from tests.cable.core.test_step_cable_behaviour import XML, cases

MATERIALS = cases.MATERIALS
PHASES = ('start', 'tighten', 'release', 'retighten', 'reset', 'hold')


class Frame(NamedTuple):
    target: dict | None
    controls: dict
    reset: np.ndarray


def initial(count):
    """Dense five-node chains with both supports constrained, in material order."""
    target = {name: value.repeat(count, axis=0) for name, value in cases.initial(1).items()}
    target['fixed'][..., -1] = True
    target['endpoint_fixed'][:] = True
    target['position'][..., 2] += np.arange(count)[:, None, None] / 512
    return target


def inputs(count, frame, previous=None):
    """Use enable on frame zero, prepare thereafter; hold omits target and overrides only speed."""
    if not 0 <= frame < len(PHASES) or (previous is None) != (frame == 0):
        raise ValueError('expected a previous commit exactly for continuation frames')
    rows = np.arange(count)
    reset = (frame == 4) & (rows % 3 == 1)
    if frame == 5:
        return Frame(None, {'speed': 0.0}, reset)

    target = initial(count)
    if previous is not None:
        for name in ('arc', 'length', 'position'):
            target[name][~reset] = previous[name][~reset]
        target['arc'][reset] += 8

    right = (rows % 2 == 0) == (frame < 2)
    target['moving'][rows, 0, right.astype(int)] = frame != 4
    velocity = np.where(right, 0.125, -0.125).astype(np.float32)
    if frame == 4:
        velocity.fill(0)
    nodes = np.where(right, -1, 0)
    target['velocity'][rows, 0, nodes, 2] = velocity
    if frame:
        target['position'][rows, 0, nodes, 2] += velocity * cases.DT

    speed = np.full((count, 1, 4), (0, -1, 1.5, -1.5, 0.25)[frame], np.float32)
    speed[1::2] *= -1
    speed[2::3, :, 1::2] *= 0.5
    load = np.zeros_like(target['position'])
    load[..., 0, 0] = 0.1875
    load[..., -1, 1] = -0.125
    controls = dict(inv_mass=0.75, external_force=load, rest_position=cases.POSE, stiffness=0.125,
                    damping=0.0625, bending_stiffness=0.03125, speed=speed, min_length=0.75, max_length=1.5)
    return Frame(target, controls, reset)


def reference(target, controls, previous=None):
    """Replay a resolved entry using restore and the per-chain reference functions."""
    speed = np.broadcast_to(controls['speed'], target['length'].shape)

    def row(data, index):
        return {name: value[index:index + 1] for name, value in data.items()}

    results = []
    for index in range(len(speed)):
        local = controls | {'speed': speed[index, 0], 'external_force': controls['external_force'][index:index + 1]}
        old = None if previous is None else row(previous, index)
        results.append(cases.reference(row(target, index), local, old))
    return {name: np.concatenate([result[name] for result in results]) for name in target}


def replay(frame, previous=None, retained=None):
    """Resolve prepare defaults from the actual preceding read and retained controls."""
    target = previous if frame.target is None else frame.target
    return reference(target, (retained or {}) | frame.controls, previous)


__all__ = ['XML', 'MATERIALS', 'PHASES', 'Frame', 'initial', 'inputs', 'reference', 'replay']
