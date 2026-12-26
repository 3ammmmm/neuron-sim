"""Cloth step state, not a Data extension of its own.

Only the host snapshot adapters need the cloth_batch_state reference.

IDs are scoped to one model: nodes use (material vertex, minimum fan face),
faces and seams use material rows, hinges use sorted interior vertex pairs.
Corner order and seam side order are significant. Never key history by slot.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="cloth_step_state",
    summary="Field layout of the cloth step state, with validation, packing and restore of batch snapshots.",
    reference=(),
    kernel=(),
    static=("STAGES", "AXES", "FIELDS", "IDENTITY", "MOTION", "VALIDITY", "HISTORY", "SCRATCH", "STATE", "BINDING",
            "ClothModel", "bind", "unpack", "pack", "restore"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ()
_GROUPS = (
    ('identity', 'int', '', 'env_id count'),
    ('identity', 'int', 'node key', 'node_id'),
    ('motion', 'real', 'node xyz', 'position velocity'),
    ('motion', 'real', 'node', 'mass'),
    ('motion', 'bool', 'node', 'fixed'),
    ('identity', 'int', 'face', 'face_id'),
    ('identity', 'int', 'face corner', 'faces'),
    ('validity', 'bool', 'face corner', 'boundary'),
    ('history', 'real', 'face tangent', 'plastic_stretch'),
    ('history', 'real', 'face mode', 'previous direction reversal damage'),
    ('identity', 'int', 'hinge', 'hinge_id'),
    ('identity', 'int', 'hinge endpoint', 'hinges'),
    ('validity', 'bool', 'hinge', 'active'),
    ('history', 'real', 'hinge', 'rest_angle'),
    ('identity', 'int', 'seam', 'seam_id'),
    ('identity', 'int', 'seam side end', 'seam_edges'),
    ('validity', 'bool', 'seam', 'seam_active'),
    ('history', 'real', 'seam', 'seam_damage'),
    ('scratch', 'real', 'face corner xyz', 'triangle_force'),
    ('scratch', 'real', 'hinge endpoint xyz', 'bending_force'),
    ('scratch', 'real', 'seam side xyz', 'point_force'),
    ('scratch', 'real', 'node xyz', 'external_force total_force reaction'),
)
_WIDTH = dict(key=2, xyz=3, corner=3, tangent=2, mode=3, endpoint=4, side=2, end=2)
AXES = MappingProxyType({name: tuple(axes.split()) for _, _, axes, names in _GROUPS for name in names.split()})
FIELDS = tuple(
    FieldSpec(name, tuple(_WIDTH.get(axis, 'n' + axis) for axis in AXES[name]), kind, 'cloth', name,
              zero=int(name == 'plastic_stretch'))
    for _, kind, _, names in _GROUPS for name in names.split()
)


def _names(role):
    return tuple(name for group, _, _, names in _GROUPS if group == role for name in names.split())


IDENTITY = _names('identity')
MOTION = _names('motion')
VALIDITY = _names('validity')
HISTORY = _names('history')
SCRATCH = _names('scratch')
STATE = tuple(spec.name for spec in FIELDS if spec.name not in SCRATCH)
BINDING = Binding('cloth_step_state', STATE, MOTION + HISTORY + VALIDITY + SCRATCH)


@dataclass(frozen=True, eq=False)
class ClothModel:
    """A private Data type scopes snapshots to this particular material binding."""

    binding: object
    reference: np.ndarray
    reference_metric: np.ndarray
    edges: np.ndarray
    fixed_nodes: np.ndarray
    data_class: type

    @property
    def nnode(self):
        return len(self.binding.initial.mass)

    @property
    def nface(self):
        return len(self.binding.initial.faces)

    @property
    def nhinge(self):
        return len(self.binding.initial.edges)

    @property
    def nseam(self):
        return len(self.binding.seam_sides)

    @property
    def nedge(self):
        return len(self.edges)

    @property
    def nfixed(self):
        return len(self.fixed_nodes)


def bind(binding, reference=None):
    """Attach a material reference to a frozen cloth_batch_state initial model.

    The Gram matrix uses edges 01 and 02. The cloth_batch_state reference_area remains the
    independent mass redistribution weight. Node capacity includes split slots.
    """
    initial = binding.initial
    if any(array.flags.writeable for array in (*initial, binding.seam_sides, binding.coordinate)):
        raise ValueError('expected frozen cloth binding')
    vertices = initial.position[:initial.count]
    reference = vertices.copy() if reference is None else np.array(reference, copy=True)
    if reference.shape != vertices.shape or reference.dtype != vertices.dtype or not np.isfinite(reference).all():
        raise ValueError('invalid material reference')
    faces = initial.faces
    if np.any((faces < 0) | (faces >= len(vertices))):
        raise ValueError('invalid material face')
    sides = binding.seam_sides
    if (sides.shape != (len(initial.seam_active), 2, 2) or binding.coordinate.shape != sides.shape[:2]
            or np.any(sides < 0) or np.any(sides >= (len(faces), 3))):
        raise ValueError('invalid seam sides')
    triangles = reference[faces]
    vectors = triangles[:, 1:] - triangles[:, :1]
    metric = vectors @ vectors.swapaxes(1, 2)
    pairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2) or not np.array_equal(edges[counts == 2], initial.edges):
        raise ValueError('inconsistent material edges')
    fixed = np.flatnonzero(initial.fixed[:initial.count])
    for array in (reference, metric, edges, fixed):
        array.setflags(write=False)
    return ClothModel(binding, reference, metric, edges, fixed, make_data_class(STATE + SCRATCH))


def _check(model, data):
    if type(data) is not model.data_class or data.dtype != model.reference.dtype:
        raise ValueError('different cloth binding')
    for spec in FIELDS:
        value = getattr(data, spec.name)
        dtype = {'int': np.int32, 'bool': np.bool_, 'real': data.dtype}[spec.kind]
        if value.shape != (data.nenv, *field_shapes(spec, model)[0]) or value.dtype != dtype:
            raise ValueError(f'invalid cloth field {spec.name}')
    damage = data.seam_damage
    if not np.all((damage >= 0) & (damage <= 1) & (~data.seam_active | (damage < 1))):
        raise ValueError('invalid seam damage or failed seam still active')


def _batch(model, data):
    from neuron_sim.cloth.core.cloth_batch_state.reference import ClothBatch

    _check(model, data)
    values = {}
    for name in STATE:
        value = getattr(data, name)
        values[name] = value.astype(int) if value.dtype == np.int32 else value.copy()
    return ClothBatch(**values)


def unpack(model, data):
    """Export a private ClothBatch after checking IDs, fans and directed references."""
    from neuron_sim.cloth.core.cloth_batch_state.reference import restore

    batch = _batch(model, data)
    restore(model.binding, batch, batch.env_id, batch)
    return batch


def _pack(model, batch):
    values = {}
    for spec in FIELDS:
        if spec.name in SCRATCH:
            shape = (len(batch.env_id), *field_shapes(spec, model)[0])
            values[spec.name] = np.zeros(shape, model.reference.dtype)
        else:
            value = getattr(batch, spec.name)
            if spec.kind == 'int' and (value.dtype.kind not in 'iu' or np.any(value > 2**31 - 1)
                                      or np.any(value < -2**31)):
                raise ValueError(f'invalid int32 field {spec.name}')
            values[spec.name] = value.astype(np.int32) if spec.kind == 'int' else value.copy()
    data = model.data_class(len(batch.env_id), model.reference.dtype, **values)
    _check(model, data)
    return data


def pack(model, batch):
    """Import all live and spare slots exactly; scratch never belongs to a snapshot."""
    data = _pack(model, batch)
    unpack(model, data)
    return data


def restore(model, target, dst_ids, source=None, src_ids=None):
    """Restore selected environments by material identity, or reset from the model."""
    from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch_state

    batch = _batch(model, target)
    saved = None if source is None else _batch(model, source)
    restored = cloth_batch_state.restore(model.binding, batch, dst_ids, saved, src_ids)
    result = _pack(model, restored)
    keep = ~np.isin(target.env_id, dst_ids)
    for name in SCRATCH:
        getattr(result, name)[keep] = getattr(target, name)[keep]
    return result
