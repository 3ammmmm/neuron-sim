"""Environment-first query ports, separate from the simulation's contact buffer."""

from dataclasses import dataclass, replace
from operator import index

import numpy as np

from neuron_sim.contact.convex_ccd.shape_query.static import extension as extension
from neuron_sim.contact.convex_ccd.shape_query.static import prepare
from neuron_sim.runtime.device_names import canonical


@dataclass(frozen=True)
class Batch:
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray
    start: np.ndarray
    rotation: np.ndarray
    displacement: np.ndarray
    hit: np.ndarray
    fraction: np.ndarray
    geom: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    overlaps: np.ndarray
    count: np.ndarray

    replace = replace

    @property
    def nenv(self):
        return len(self.start)

    @property
    def dtype(self):
        return self.start.dtype


def _poses(model, data):
    """The geom poses of every environment, and which environments have poses that are not finite.

    The poses of such an environment (one that diverged) are replaced by the origin and the identity, so
    that its row computes finite values; ``shape_query`` then reports that row as a miss.
    """
    size = len(data.geom_xpos)
    positions = np.broadcast_to(np.asarray(data.geom_xpos, model.dtype), (size, model.ngeom, 3))
    matrices = np.asarray(data.geom_xmat, model.dtype).reshape(size, model.ngeom, 3, 3)
    diverged = ~(np.isfinite(positions).all(axis=(1, 2)) & np.isfinite(matrices).all(axis=(1, 2, 3)))
    if diverged.any():
        positions, matrices = positions.copy(), matrices.copy()
        positions[diverged] = 0
        matrices[diverged] = np.eye(3, dtype=model.dtype)
    return positions, matrices, diverged


def batch(model, data, start, rotation, displacement=0.):
    """Broadcast one pose or accept one world pose per environment.

    ``start``, ``rotation`` and ``displacement`` must be finite (``ValueError`` naming the input). Geom
    poses that are not finite are replaced in their own environment only (see ``shape_query``).
    """
    size = len(data.geom_xpos)

    def port(name, value, *tail):
        array = np.broadcast_to(np.asarray(value, model.dtype), (size, *tail))
        if not np.isfinite(array).all():
            raise ValueError(f'nonfinite query input: {name}')
        return array

    positions, matrices, _ = _poses(model, data)
    return Batch(positions, matrices,
                 port('start', start, 3), port('rotation', rotation, 3, 3), port('displacement', displacement, 3),
                 np.zeros(size, bool),
                 np.full(size, -1., model.dtype), np.full(size, -1, np.int32), np.zeros((size, 3), model.dtype),
                 np.zeros((size, 3), model.dtype), np.full((size, model.ngeom), -1, np.int32), np.zeros(size, np.int32))


def _trn(model, query, inputs, shape):
    from neuron_sim.runtime import device as _device
    from neuron_sim.contact.convex_ccd.shape_query.kernel import build

    if inputs.dtype != np.float32:
        raise TypeError('Trainium queries require float32')
    key = (__name__, shape, tuple(identity for identity, _ in query.targets))
    kernel = model.cache(key, lambda: build(query))
    fields = {name: (value.shape[1:], value.dtype) for name, value in vars(inputs).items()}
    tensors = {name: [] for name in fields}
    for args in kernel.batches(inputs):
        for name, array in zip(kernel.reads, args, strict=True):
            tensors[name].append(_device._upload_batch(array, name, None))
        for name in kernel.writes:
            tensors[name].append(None)
    state = _device.DeviceData(inputs.nenv, inputs.dtype, fields, tensors, {})
    _device._launch(model, state, kernel, [])
    return inputs.replace(**{name: _device.read_field(state, name) for name in kernel.writes})


def _expanded(model, shape, candidates):
    """Source geom IDs of a model with decomposed meshes to the IDs of its convex pieces.

    The moving shape must be one piece; a candidate stands for all of its pieces.
    """
    source = np.asarray(model.geom_source)
    count = int(model.nsourcegeom)

    def pieces(geom):
        geom = index(geom)
        if not 0 <= geom < count:
            raise IndexError(geom)
        return np.flatnonzero(source == geom).tolist()

    moving = pieces(shape)
    if len(moving) != 1:
        raise ValueError(f'geom {index(shape)} is a mesh decomposed into {len(moving)} convex pieces; '
                         'it cannot be the moving shape')
    if candidates is not None:
        candidates = [piece for geom in candidates for piece in pieces(geom)]
    return moving[0], candidates


def _miss(result, diverged):
    """Report the environments whose geom poses are not finite as a miss: no hit, no geom, no overlap."""
    if not diverged.any():
        return result
    rows = diverged[:, None]
    return result.replace(
        hit=np.where(diverged, False, result.hit).astype(result.hit.dtype),
        fraction=np.where(diverged, -1, result.fraction).astype(result.fraction.dtype),
        geom=np.where(diverged, -1, result.geom).astype(result.geom.dtype),
        point=np.where(rows, 0, result.point).astype(result.point.dtype),
        normal=np.where(rows, 0, result.normal).astype(result.normal.dtype),
        overlaps=np.where(rows, -1, result.overlaps).astype(result.overlaps.dtype),
        count=np.where(diverged, 0, result.count).astype(result.count.dtype))


def _source(model, result):
    """Report ``geom`` and ``overlaps`` on the source geoms: a source overlaps when any of its pieces does."""
    source = np.asarray(model.geom_source)
    geom = np.where(result.geom >= 0, source[np.maximum(result.geom, 0)], -1).astype(result.geom.dtype)
    overlaps = np.full((result.nenv, int(model.nsourcegeom)), -1, result.overlaps.dtype)
    for piece, owner in enumerate(source):
        overlaps[result.overlaps[:, piece] >= 0, owner] = owner
    count = (overlaps >= 0).sum(axis=1, dtype=result.count.dtype)
    return result.replace(geom=geom, overlaps=overlaps, count=count)


def shape_query(model, data, shape, start, rotation, displacement=0., *, candidates=None, device='reference'):
    """Sweep at fixed orientation on [0,1]; overlaps[:, id] is id or -1 at t=0.

    Touching counts. Initial overlap wins even when separating. Ties go to
    the lowest geom ID. Misses return -1 for fraction and geom, zero vectors.
    Normals point from target to query. For initial convex penetration use
    the center direction (+X if coincident) and a target support point,
    not an EPA manifold. A plane returns the projected leading vertex.
    The moving shape is a sphere, capsule, box or convex mesh; targets are those types and planes.
    With candidates=None other geoms (ellipsoids, cylinders, height fields, SDF geoms) are skipped
    and keep overlaps -1; naming one in candidates raises ValueError.
    For resident Sim steps enable extension(shape, candidates) once and write
    start, rotation and displacement before each step instead of uploading a snapshot.
    On a model with decomposed meshes (``geom_source``), ``shape``, ``candidates``, ``geom`` and
    ``overlaps`` use the source geom IDs, as contacts do: a candidate stands for all of its convex pieces,
    ``overlaps`` has one column per source geom, and a decomposed mesh cannot be the moving shape.
    A nonfinite ``start``, ``rotation`` or ``displacement`` raises ValueError naming it. An environment
    whose geom poses are not finite (one that diverged) is reported as a miss (hit False, fraction and
    geom -1, zero vectors, overlaps -1, count 0); every other environment gets its answer.
    """
    device = canonical(device)
    decomposed = 'geom_source' in model.arrays
    if decomposed:
        shape, candidates = _expanded(model, shape, candidates)
    query = prepare(model, shape, candidates)
    inputs = batch(model, data, start, rotation, displacement)
    diverged = _poses(model, data)[2]
    if device == 'reference':
        from neuron_sim.contact.convex_ccd.shape_query.reference import run
        result = run(query, inputs)
    elif device == 'sim':
        from neuron_sim.contact.convex_ccd.shape_query.kernel import build
        result = build(query).simulate(inputs)
    elif device == 'trn':
        result = _trn(model, query, inputs, shape)
    else:
        raise ValueError(f'unknown device {device}')
    result = _miss(result, diverged)
    return _source(model, result) if decomposed else result
