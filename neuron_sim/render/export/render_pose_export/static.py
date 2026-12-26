"""Stable scene IDs for external pose exchange, independent of output order."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout_render import ray_geom_mask
from neuron_sim.types import Binding, Data, Model

STAGES = ('mj_fwdPosition',)
SOURCES = ('time', 'xpos', 'xmat', 'geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat')


class SceneObject(NamedTuple):
    index: int
    kind: str
    model_id: int
    name: str
    body_id: int
    visible: bool


def scene_objects(m: Model, keys=None) -> tuple[SceneObject, ...]:
    """Select unique (kind, model_id) keys; default order is body, geom, cam.

    Index counts all objects including world and hidden geoms. Visibility is
    renderer eligibility, not camera occlusion. Names need not be unique.
    """
    def build():
        names = m.names.tobytes()
        keep = ray_geom_mask(m)
        objects = {}
        for kind in ('body', 'geom', 'cam'):
            for model_id, start in enumerate(getattr(m, f'name_{kind}adr')):
                name = names[start:names.index(b'\0', start)].decode()
                body = model_id if kind == 'body' else int(getattr(m, f'{kind}_bodyid')[model_id])
                visible = kind != 'geom' or bool(keep[model_id])
                objects[kind, model_id] = SceneObject(len(objects), kind, model_id, name, body, visible)
        return objects

    objects = m.cache('render_pose_export', build)
    if keys is None:
        return tuple(objects.values())
    selected = []
    seen = set()
    for kind, model_id in keys:
        key = kind, model_id
        if (not isinstance(model_id, (int, np.integer)) or isinstance(model_id, bool)
                or key not in objects or key in seen):
            raise ValueError(f'invalid or duplicate scene object: {key}')
        selected.append(objects[key])
        seen.add(key)
    return tuple(selected)


@dataclass(frozen=True)
class RenderPoseState:
    """Carry between calls for a fixed model, environment order and object tuple.

    objects is static metadata, not a tensor port. generation, frame and front
    are int64[E]; front selects slot 0/1. Slot arrays are real[E,2,...],
    pending arrays real[E,...], with tails (), (O,3) and (O,3,3) in objects
    order. pending_frame is int64[E,7] in SOURCES order; -1 means empty.
    """

    objects: tuple[SceneObject, ...]
    generation: np.ndarray
    frame: np.ndarray
    front: np.ndarray
    buffer_time: np.ndarray
    buffer_xpos: np.ndarray
    buffer_xmat: np.ndarray
    pending_frame: np.ndarray
    pending_time: np.ndarray
    pending_xpos: np.ndarray
    pending_xmat: np.ndarray


STATE = tuple(field.name for field in fields(RenderPoseState) if field.name != 'objects')
BINDING = Binding('render_pose_export',
                  SOURCES + ('source_frame', 'source_generation', 'reset') + STATE,
                  STATE + ('updated', 'render_time', 'render_xpos', 'render_xmat'))


@dataclass(frozen=True)
class RenderPoseExchange(RenderPoseState):
    """Borrow Data axes unchanged, int64[E,7] tags and bool[E] reset before ingest."""

    time: np.ndarray
    xpos: np.ndarray
    xmat: np.ndarray
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray
    cam_xpos: np.ndarray
    cam_xmat: np.ndarray
    source_frame: np.ndarray
    source_generation: np.ndarray
    reset: np.ndarray

    def inputs(self):
        return tuple(getattr(self, name) for name in BINDING.reads)

    def validate_reset(self):
        if np.any(self.generation[self.reset] == np.iinfo(np.int64).max):
            raise OverflowError('generation exhausted')

    def commit(self, outputs):
        return RenderPoseResult(self.objects, **dict(zip(BINDING.writes, outputs, strict=True)))


@dataclass(frozen=True)
class RenderPoseResult(RenderPoseState):
    """New carry plus bool[E] commit bits and independent real[E,...] front values."""

    updated: np.ndarray
    render_time: np.ndarray
    render_xpos: np.ndarray
    render_xmat: np.ndarray

    def outputs(self):
        return tuple(getattr(self, name) for name in BINDING.writes)


def _sources(m, data):
    if data.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pose fields')
    shapes = [(data.nenv,)]
    for count in (m.nbody, m.ngeom, m.ncam):
        shapes.extend(((data.nenv, count, 3), (data.nenv, count, 3, 3)))
    values = {}
    for name, shape in zip(SOURCES, shapes, strict=True):
        value = getattr(data, name)
        if value.shape != shape or value.dtype != data.dtype:
            raise ValueError(f'{name}: incompatible pose layout')
        values[name] = value
    return values


def initial_state(m: Model, template: Data, keys=None) -> RenderPoseState:
    objects = scene_objects(m, keys)
    _sources(m, template)
    size = template.nenv
    frame = np.full(size, -1, np.int64)
    pos = np.zeros((size, len(objects), 3), template.dtype)
    mat = np.zeros((*pos.shape, 3), template.dtype)
    time = np.zeros(size, template.dtype)
    buffers = (np.zeros((size, 2, *value.shape[1:]), template.dtype) for value in (time, pos, mat))
    return RenderPoseState(objects, np.zeros_like(frame), frame, np.zeros_like(frame), *buffers,
                           np.full((size, len(SOURCES)), -1, np.int64), time, pos, mat)


def source_groups(objects):
    """Yield source column, output slots and corresponding model IDs."""
    for kind, column in (('body', 1), ('geom', 3), ('cam', 5)):
        slots = [slot for slot, obj in enumerate(objects) if obj.kind == kind]
        if slots:
            yield column, slots, [objects[slot].model_id for slot in slots]


def make_exchange(m: Model, data: Data, previous: RenderPoseState, frame, generation, *, reset_ids=()):
    """Bind old state and candidates. Only time and selected kinds require tags."""
    if previous.frame.shape != (data.nenv,) or previous.buffer_time.dtype != data.dtype:
        raise ValueError('pose batch or precision changed')
    sources = _sources(m, data)
    required = [0]
    for column, _, _ in source_groups(previous.objects):
        required.extend((column, column + 1))

    def tags(source):
        result = np.full((data.nenv, len(SOURCES)), -1, np.int64)
        for column in required:
            name = SOURCES[column]
            vector = np.asarray(source[name] if isinstance(source, Mapping) else source)
            if vector.shape != (data.nenv,) or vector.dtype.kind != 'i':
                raise ValueError('frame and generation must be signed integer vectors')
            result[:, column] = vector
        return result

    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be an integer vector')
    if np.any(ids < 0) or np.any(ids >= data.nenv):
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(data.nenv, bool)
    reset[ids.astype(np.intp)] = True
    state = {name: getattr(previous, name) for name in STATE}
    return RenderPoseExchange(previous.objects, **state, **sources, source_frame=tags(frame),
                              source_generation=tags(generation), reset=reset)
