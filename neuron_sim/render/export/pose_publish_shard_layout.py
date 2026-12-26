"""Host routes for committed step_pose_export frames, never pending or back slots."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import plan
from neuron_sim.render.export import step_pose_export
from neuron_sim.render.export.render_pose_export.static import SceneObject
from neuron_sim.render.export.render_pose_export.reference import RenderPoseFrame

OPERATOR = Operator(
    name="pose_publish_shard_layout",
    summary="Host routes for committed pose export frames across environment shards.",
    reference=(),
    kernel=(),
    static=(),
    host=("PoseRow", "PosePublication", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class PoseRow:
    env: int
    shard: int
    local: int
    generation: int
    frame: int
    time: np.floating
    updated: bool

    @property
    def phase(self):
        return 'initial' if self.frame == 0 else 'integrate'


def _times(time, count, dtype):
    values = np.asarray(time)
    if values.shape != (count,) or values.dtype != dtype:
        raise ValueError('expected one simulation time per global environment')
    return values


@dataclass(frozen=True)
class PosePublication:
    placement: environment_shards.EnvironmentShards
    objects: tuple[SceneObject, ...]
    rows: tuple[PoseRow, ...]
    dtype: np.dtype

    def advance(self, time):
        """One integrate/advance, not forward or step(0). Time is from physics."""
        times = _times(time, len(self.rows), self.dtype)
        if any(row.frame == np.iinfo(np.int64).max for row in self.rows):
            raise OverflowError('pose frame exhausted')
        return replace(self, rows=tuple(replace(row, frame=row.frame + 1, time=times[row.env], updated=True)
                                        for row in self.rows))

    def reset(self, env_ids, time):
        """Republish selected initial frames; time is the full post-reset vector."""
        times = _times(time, len(self.rows), self.dtype)
        selected = {self.placement.local(env) for env in env_ids}
        if not selected:
            return self
        rows = []
        for row in self.rows:
            if (row.shard, row.local) in selected:
                if row.generation == np.iinfo(np.int64).max:
                    raise OverflowError('pose generation exhausted')
                rows.append(replace(row, generation=row.generation + 1, frame=0, time=times[row.env], updated=True))
            else:
                rows.append(replace(row, updated=False))
        return replace(self, rows=tuple(rows))

    def slots(self, objects):
        """Local object slots in the global extension's declaration order."""
        by_index = {obj.index: slot for slot, obj in enumerate(objects)}
        if len(objects) != len(self.objects) or set(objects) != set(self.objects):
            raise ValueError('shard scene object mismatch')
        return tuple(by_index[obj.index] for obj in self.objects)

    def read(self, parts, env_ids=None):
        """Gather (global_ids, RenderPoseFrame) pairs in core order into owned arrays.

        A core untouched by a partial reset retains its previous local commit
        bits. Only cores participating in this publication have fresh bits.
        """
        parts = tuple(parts)
        self.placement.check_inverse(ids for ids, _ in parts)
        sources = []
        count = len(self.objects)
        for shard, (_, source) in zip(self.placement.shards, parts, strict=True):
            slots = self.slots(source.objects)
            shapes = ((), (), (), (), (count, 3), (count, 3, 3))
            dtypes = (np.int64, np.int64, np.bool_, self.dtype, self.dtype, self.dtype)
            for value, tail, dtype in zip(source[1:], shapes, dtypes, strict=True):
                if value.shape != (shard.nenv, *tail) or value.dtype != dtype:
                    raise ValueError('invalid pose shard layout')
            sources.append((source, list(slots)))

        ids = range(len(self.rows)) if env_ids is None else tuple(env_ids)
        size = len(ids)
        result = RenderPoseFrame(self.objects, np.empty(size, np.int64), np.empty(size, np.int64),
                                 np.empty(size, bool), np.empty(size, self.dtype),
                                 np.empty((size, count, 3), self.dtype), np.empty((size, count, 3, 3), self.dtype))
        active = {row.shard for row in self.rows if row.updated}
        for target, env in enumerate(ids):
            core, local = self.placement.local(env)
            row = self.rows[env]
            source, slots = sources[core]
            if (source.generation[local] != row.generation or source.frame[local] != row.frame
                    or source.time[local] != row.time or (core in active and source.updated[local] != row.updated)):
                raise ValueError(f'pose publication mismatch for environment {env}')
            result.generation[target] = row.generation
            result.frame[target] = row.frame
            result.updated[target] = row.updated
            result.time[target] = row.time
            result.xpos[target] = source.xpos[local, slots]
            result.xmat[target] = source.xmat[local, slots]
        return result


def build(model, data, groups, *, G=1):
    """Describe enable's generation-zero publication on an unpadded global batch."""
    objects = step_pose_export._objects(model)
    binding = step_pose_export.declared(model)
    if binding is None or not any(step.stage == 'integrate' and step.group == 'advance' and step.extension is not None
                                  and step.extension.binding == binding for step in plan.build_plan(model).steps):
        raise ValueError('missing pose advance stage')
    placement = environment_shards.build(model, data, groups, G=G)
    times = _times(data.time, data.nenv, data.dtype)
    rows = tuple(PoseRow(env, core, local, 0, 0, times[env], True)
                 for env, (core, local) in enumerate(placement.locations))
    return PosePublication(placement, objects, rows, data.dtype)
