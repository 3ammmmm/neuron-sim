"""Plays a per-environment control timeline into the simulation's ctrl at the simulation time.

``sim.tool('view_action_chunks', chunks=timeline)`` advances the timeline's clocks to each
environment's ``time``, writes the control of the current interval into ``ctrl`` where an interval is
active (elsewhere ``ctrl`` keeps its value) and returns ``{'ctrl': written ctrl, 'view': ActionView}``.
The timeline is the operator's ``ActionChunks(nenv, capacity, nu)``: the reference role's class on the
reference device, the kernel role's (float32) on the simulator and the trainium device. Edits, cancel,
undo and reset are its own methods; reset its rows when the simulation resets them, since the clocks
never run backwards.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.device_names import LONG_NAMES


def _timeline(device):
    if device == 'reference':
        return ops.reference('view_action_chunks', 'ActionChunks')
    from neuron_sim.actuation.core.view_action_chunks.kernel import ActionChunks

    return ActionChunks


def run(time, ctrl, device, chunks):
    kind = _timeline(device)
    if not isinstance(chunks, kind):
        raise TypeError(f'view_action_chunks: on device {LONG_NAMES.get(device, device)!r} the timeline is '
                        f'{kind.__module__}.ActionChunks')
    if chunks.time.shape != time.shape or chunks.ctrl.shape[2] != ctrl.shape[1]:
        raise ValueError(f'view_action_chunks: expected a timeline of {time.shape[0]} environments '
                         f'and {ctrl.shape[1]} controls')
    view = ops.run('view_action_chunks', chunks, time, device=device)
    played = np.where(view.valid[:, None], view.ctrl.astype(ctrl.dtype), ctrl)
    return {'ctrl': played, 'view': view}
