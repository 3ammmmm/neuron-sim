"""Portable array checkpoints for unpadded cloth_step_state Data."""

from collections.abc import Mapping

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.cloth.core import cloth_step_state as state

OPERATOR = Operator(
    name="cloth_restart",
    summary="Save and restore portable array checkpoints of cloth step state.",
    reference=(),
    kernel=(),
    static=("save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

_FACE = tuple(name for name in state.HISTORY if state.AXES[name][0] == 'face')
_FIELDS = ('env_id', 'count', 'node_id', 'faces', 'active', 'seam_active', *state.MOTION, *state.HISTORY)


def _material(model):
    initial = model.binding.initial
    return dict(reference=model.reference, triangles=initial.faces, area=initial.reference_area,
                edges=initial.edges, sides=model.binding.seam_sides, coordinate=model.binding.coordinate,
                initial_seam=initial.seam_active)


def save(model, data):
    """Return independent np.savez-ready arrays. Only node slots remain environment-local."""
    state.unpack(model, data)
    saved = {name: value.copy() for name, value in _material(model).items()}
    rows = np.arange(data.nenv)[:, None]
    width = data.count.max(initial=0)
    orders = {axis: np.argsort(getattr(data, axis + '_id'), axis=1) for axis in ('face', 'hinge', 'seam')}
    for name in _FIELDS:
        value = getattr(data, name)
        axes = state.AXES[name]
        if axes and axes[0] == 'node':
            value = value[:, :width]
        saved[name] = value[rows, orders[axes[0]]] if axes and axes[0] in orders else value.copy()
    return saved


def _permutation(ids, size):
    order = np.arange(size)
    if ids is None:
        return order
    ids = np.asarray(ids)
    if ids.shape != order.shape or (size and ids.dtype.kind not in 'iu') or not np.array_equal(np.sort(ids), order):
        raise ValueError('expected a material ID permutation')
    return ids.astype(int)


def _mapping(model, saved, vertex, face, seam):
    vertex = _permutation(vertex, len(model.reference))
    face = _permutation(face, model.nface)
    seam = _permutation(seam, model.nseam)
    material = _material(model)
    inverse = np.argsort(vertex)
    sides = material['sides'][seam]
    sides[..., 0] = np.argsort(face)[sides[..., 0]]
    edges = np.sort(inverse[material['edges']], axis=1)
    hinge = np.lexsort((edges[:, 1], edges[:, 0]))
    expected = dict(reference=model.reference[vertex], triangles=inverse[material['triangles'][face]],
                    area=material['area'][face], edges=edges[hinge], sides=sides,
                    coordinate=material['coordinate'][seam], initial_seam=material['initial_seam'][seam])
    for name, value in expected.items():
        if value.dtype != saved[name].dtype or not np.array_equal(value, saved[name]):
            raise ValueError(f'incompatible cloth material: {name}')
    return inverse, face, hinge, seam


def _validate(model, saved):
    if set(saved) != set(_material(model)) | set(_FIELDS):
        raise ValueError('invalid cloth checkpoint fields')
    plain = sorted(name for name, value in saved.items() if not isinstance(value, np.ndarray))
    if plain:
        raise ValueError(f'invalid cloth checkpoint fields: {plain} are not arrays')
    if saved['env_id'].ndim != 1:
        raise ValueError('invalid cloth checkpoint fields')
    if saved['count'].dtype != np.int32 or saved['count'].shape != saved['env_id'].shape:
        raise ValueError('invalid checkpoint counts')
    width = saved['count'].max(initial=0)
    types = dict(real=model.reference.dtype, int=np.int32, bool=np.bool_)
    for spec in state.FIELDS:
        if spec.name not in _FIELDS:
            continue
        value = saved[spec.name]
        dimensions = field_shapes(spec, model)[0]
        if spec.name in ('node_id', *state.MOTION):
            dimensions = (width, *dimensions[1:])
        shape = (len(saved['env_id']), *dimensions)
        if value.shape != shape or value.dtype != types[spec.kind]:
            raise ValueError(f'invalid checkpoint field: {spec.name}')


def _node_slots(batch, row, inverse, face, keys, faces):
    count = batch.count[row]
    triangles = batch.faces[row, face]
    anchor = np.full(count, len(face))
    np.minimum.at(anchor, triangles, np.arange(len(face))[:, None])
    anchor[anchor == len(face)] = -1
    vertices = inverse[batch.node_id[row, :count, 0]]
    lookup = {tuple(key): slot for slot, key in enumerate(keys[:count])}
    slots = np.array([lookup.get(key, -1) for key in zip(vertices, anchor, strict=True)], int)
    if np.any(slots < 0) or not np.array_equal(slots[triangles], faces):
        raise ValueError('inconsistent cloth fans or face connections')
    return slots


def restore(model, target, saved, dst_ids=None, src_ids=None, *, vertex_map=None, face_map=None, seam_map=None):
    """Copy selected logical environments, preserving destination IDs and slot order.

    Material permutations map saved IDs to destination IDs without changing
    triangle corners or stitch direction. By default all target IDs match by name.
    ``saved`` is the mapping of save, or np.load of the file it was written to;
    anything else (the bytes of another restart tool, a path) is refused.
    """
    from neuron_sim.cloth.core.cloth_batch_state import reference as cloth

    if not isinstance(saved, Mapping):
        raise ValueError('cloth_restart: saved must be the arrays returned by save (a mapping, or np.load of '
                         f'them), not {type(saved).__name__}')
    saved = dict(saved)
    _validate(model, saved)
    inverse, face, hinge, seam = _mapping(model, saved, vertex_map, face_map, seam_map)
    dst = cloth._ids(target.env_id if dst_ids is None else dst_ids)
    rows = cloth._slots(cloth._ids(saved['env_id']), dst if src_ids is None else cloth._ids(src_ids))
    if len(rows) != len(dst):
        raise ValueError('mismatched environment counts')
    active = saved['active'][rows][:, np.argsort(hinge)]
    stitched = saved['seam_active'][rows][:, np.argsort(seam)]
    batch = cloth.create(model.binding, dst, ~active, ~stitched)
    if not np.array_equal(batch.seam_active, stitched) or not np.array_equal(batch.count, saved['count'][rows]):
        raise ValueError('invalid seam validity or node count')
    for row, source in enumerate(rows):
        slots = _node_slots(batch, row, inverse, face, saved['node_id'][source], saved['faces'][source])
        for name in state.MOTION:
            getattr(batch, name)[row, :len(slots)] = saved[name][source, slots]
    for name in _FACE:
        getattr(batch, name)[:, face] = saved[name][rows]
    batch.rest_angle[:, hinge] = saved['rest_angle'][rows]
    batch.seam_damage[:, seam] = saved['seam_damage'][rows]
    return state.restore(model, target, dst, state.pack(model, batch))
