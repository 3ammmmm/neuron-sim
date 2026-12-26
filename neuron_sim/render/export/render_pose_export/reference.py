"""Publish retained poses from already refreshed Data, without stepping physics.

Right-handed MuJoCo world XYZ, model length units. For each (env, object),
world = xpos + xmat @ local; camera forward is -Z, up is +Y, not a view matrix.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.export.render_pose_export.static import (
    BINDING,
    STAGES,
    STATE,
    RenderPoseExchange,
    RenderPoseResult,
    RenderPoseState,
    SceneObject,
    initial_state,
    make_exchange,
    source_groups,
)
from neuron_sim.types import Data, Model

__all__ = ['BINDING', 'STAGES', 'RenderPoseFrame', 'RenderPosePublisher', 'run']


class RenderPoseFrame(NamedTuple):
    objects: tuple[SceneObject, ...]
    generation: np.ndarray
    frame: np.ndarray
    updated: np.ndarray
    time: np.ndarray
    xpos: np.ndarray
    xmat: np.ndarray


def run(m: Model, data: RenderPoseExchange) -> RenderPoseResult:
    """Stage the newest field versions, swapping only rows with a complete frame."""
    data.validate_reset()
    state = RenderPoseState(data.objects, **{name: getattr(data, name).copy() for name in STATE})
    state.generation[data.reset] += 1
    for name in STATE[1:]:
        getattr(state, name)[data.reset] = -1 if name in ('frame', 'pending_frame') else 0

    accept = ((data.source_generation == state.generation[:, None])
              & (data.source_frame > state.frame[:, None])
              & (data.source_frame > state.pending_frame))
    state.pending_frame[accept] = data.source_frame[accept]
    state.pending_time[accept[:, 0]] = data.time[accept[:, 0]]
    candidate = state.pending_frame[:, 0]
    updated = candidate > state.frame
    sources = data.inputs()
    for column, slots, ids in source_groups(data.objects):
        for index, target in enumerate((state.pending_xpos, state.pending_xmat), column):
            rows = np.flatnonzero(accept[:, index])[:, None]
            target[rows, slots] = sources[index][rows, ids]
            updated &= state.pending_frame[:, index] == candidate

    state.frame[updated] = candidate[updated]
    state.front[updated] = 1 - state.front[updated]
    back = updated, state.front[updated]
    front = np.arange(len(updated)), state.front
    visible = []
    for buffer, pending in ((state.buffer_time, state.pending_time), (state.buffer_xpos, state.pending_xpos),
                            (state.buffer_xmat, state.pending_xmat)):
        buffer[back] = pending[updated]
        visible.append(buffer[front])
    return data.commit((*(getattr(state, name) for name in STATE), updated, *visible))


class RenderPosePublisher:
    """Single writer for a fixed model, batch and ordered object selection.

    Supply signed (nenv,) frame and generation vectors, or mappings of field
    names to such vectors for independently refreshed sources. All selected
    position/rotation fields and time must agree before a row advances.
    Initial generation is zero; reset_ids increments it before ingestion.
    Frame -1 means no valid snapshot; otherwise unchanged rows retain poses.
    """

    def __init__(self, m: Model, template: Data, keys=None):
        self._model = m
        self._state = initial_state(m, template, keys)
        self.objects = self._state.objects

    def publish(self, data: Data, frame, generation, *, reset_ids=()) -> RenderPoseFrame:
        exchange = make_exchange(self._model, data, self._state, frame, generation, reset_ids=reset_ids)
        result = run(self._model, exchange)
        self._state = result
        return RenderPoseFrame(self.objects, result.generation.copy(), result.frame.copy(), result.updated,
                               result.render_time, result.render_xpos, result.render_xmat)
