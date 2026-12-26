"""Identity-based cloth snapshots, independent of the public Data registry."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_crease_history.reference import cloth_crease_history
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance
from neuron_sim.cloth.seams.cloth_tear_topology.reference import ClothTopology, cloth_tear_topology, initialize


class ClothBinding(NamedTuple):
    initial: ClothTopology
    seam_sides: np.ndarray
    coordinate: np.ndarray


class ClothBatch(NamedTuple):
    env_id: np.ndarray
    count: np.ndarray
    node_id: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    mass: np.ndarray
    fixed: np.ndarray
    face_id: np.ndarray
    faces: np.ndarray
    boundary: np.ndarray
    plastic_stretch: np.ndarray
    previous: np.ndarray
    direction: np.ndarray
    reversal: np.ndarray
    damage: np.ndarray
    hinge_id: np.ndarray
    hinges: np.ndarray
    active: np.ndarray
    rest_angle: np.ndarray
    seam_id: np.ndarray
    seam_edges: np.ndarray
    seam_active: np.ndarray
    seam_damage: np.ndarray


def bind(position, velocity, faces, reference_area, mass, capacity, *, fixed=False, plastic_stretch=1.,
         rest_angle=0., seam_sides=(), coordinate=0.5, seam_active=True):
    """Freeze one unbatched model. Each stitch side is (material face, start corner).

    Material IDs are model row numbers; hinges use the tear topology's sorted interior edges.
    The two sides of a hinge stay in model order, not current face slot order.
    """
    sides = np.asarray(seam_sides)
    if sides.shape == (0,):
        sides = np.empty((0, 2, 2), int)
    if sides.ndim != 3 or sides.shape[1:] != (2, 2) or sides.dtype.kind not in 'iu' or np.any(sides < 0) or np.any(
            sides >= (len(faces), 3)):
        raise ValueError('invalid seam face or corner')
    weights = np.broadcast_to(np.asarray(coordinate, dtype=position.dtype), sides.shape[:2]).copy()
    if not np.all((weights >= 0) & (weights <= 1)):
        raise ValueError('invalid seam coordinate')
    topology = initialize(position[None], velocity[None], faces, reference_area, mass, capacity, fixed=fixed,
                          plastic_stretch=plastic_stretch, rest_angle=rest_angle,
                          seam_active=np.broadcast_to(seam_active, (len(sides),)))
    initial = ClothTopology(topology.edges, topology.sides, *(array[0].copy() for array in topology[2:]))
    model = ClothBinding(initial, sides.astype(int), weights)
    for array in (*initial, model.seam_sides, weights):
        array.setflags(write=False)
    return model


def _ids(values):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected a vector of integer IDs')
    if not isinstance(values, np.ndarray) and any(isinstance(key, (bool, np.bool_)) for key in values):
        raise ValueError('boolean IDs are not allowed')
    if np.any(ids < 0) or np.any(ids > np.iinfo(int).max):
        raise ValueError('expected nonnegative integer IDs')
    return ids.astype(int)


def _slots(ids, keys):
    lookup = {key: slot for slot, key in enumerate(ids)}
    if len(lookup) != len(ids) or any(key not in lookup for key in keys):
        raise ValueError('duplicate or unknown identity')
    return np.array([lookup[key] for key in keys], int)


def _edges(model, faces):
    face, corner = model.seam_sides.transpose(2, 0, 1)
    return faces[:, face[..., None], (corner[..., None] + np.arange(2)) % 3]


def _nodes(model, topology):
    """A split point is identified by its material vertex and lowest incident face."""
    initial = model.initial
    keys = np.full((*topology.mass.shape, 2), -1, int)
    keys[:, :initial.count, 0] = np.arange(initial.count)
    for row, faces in enumerate(topology.faces):
        keys[row, faces, 0] = initial.faces
        anchor = np.full(len(keys[row]), len(faces), int)
        np.minimum.at(anchor, faces, np.arange(len(faces))[:, None])
        keys[row, :, 1] = np.where(anchor == len(faces), -1, anchor)
    return keys


def create(model, env_id, release=False, seam_release=False):
    """Allocate a batch, optionally applying tear-topology cuts in material order."""
    ids = _ids(env_id)
    if len(np.unique(ids)) != len(ids):
        raise ValueError('duplicate environment')

    def batch(value):
        return np.broadcast_to(value, (len(ids), *value.shape))

    initial = model.initial
    base = ClothTopology(initial.edges, initial.sides, *map(batch, initial[2:]))
    state, accepted = cloth_tear_topology(base, release, seam_release)
    if not accepted.all():
        raise ValueError('insufficient split capacity')
    modes = np.zeros(state.faces.shape, state.position.dtype)
    return ClothBatch(ids, state.count, _nodes(model, state), state.position, state.velocity, state.mass, state.fixed,
                      batch(np.arange(len(initial.faces))).copy(), state.faces, state.boundary, state.plastic_stretch,
                      modes, modes.copy(), modes.copy(), modes.copy(), batch(np.arange(len(initial.edges))).copy(),
                      state.hinges, state.active, state.rest_angle, batch(np.arange(len(model.seam_sides))).copy(),
                      _edges(model, state.faces), state.seam_active, np.zeros(state.seam_active.shape, modes.dtype))


def _check_layout(model, data):
    for value, template in zip(data, create(model, []), strict=True):
        if value.shape != (len(data.env_id), *template.shape[1:]) or value.dtype != template.dtype:
            raise ValueError('incompatible cloth layout')
    return _ids(data.env_id)


def _order(ids):
    return _slots(ids, range(len(ids)))


def _verify(model, data, row):
    """Replay releases and verify all stored references against the resulting fans."""
    face = _order(data.face_id[row])
    hinge = _order(data.hinge_id[row])
    seam = _order(data.seam_id[row])
    clean = create(model, [data.env_id[row]], ~data.active[row, hinge], ~data.seam_active[row, seam])
    count = clean.count[0]
    if data.count[row] != count:
        raise ValueError('invalid node count')
    node = _slots(list(map(tuple, data.node_id[row, :count])), list(map(tuple, clean.node_id[0, :count])))
    live = clean.active[0]
    if not (np.array_equal(data.faces[row, face], node[clean.faces[0]])
            and np.array_equal(data.boundary[row, face], clean.boundary[0])
            and np.array_equal(data.hinges[row, hinge[live]], node[clean.hinges[0, live]])
            and not data.hinges[row, hinge[~live]].any() and not data.rest_angle[row, hinge[~live]].any()
            and np.array_equal(data.seam_edges[row, seam], node[clean.seam_edges[0]])
            and np.array_equal(data.seam_active[row, seam], clean.seam_active[0])):
        raise ValueError('invalid cloth reference')
    return clean, node, face, hinge, seam


def _read(model, data, row):
    clean, node, face, hinge, seam = _verify(model, data, row)
    for name in ('position', 'velocity', 'mass', 'fixed'):
        getattr(clean, name)[0, :len(node)] = getattr(data, name)[row, node]
    for name in ('plastic_stretch', 'previous', 'direction', 'reversal', 'damage'):
        getattr(clean, name)[0] = getattr(data, name)[row, face]
    clean.rest_angle[0] = data.rest_angle[row, hinge]
    clean.seam_damage[0] = data.seam_damage[row, seam]
    return clean


def _write(result, row, clean):
    count = clean.count[0]
    old = result.node_id[row, :result.count[row]]
    slots = {tuple(key): index for index, key in enumerate(old[:count])}
    node = np.array([slots.get(tuple(key), -1) for key in clean.node_id[0, :count]], int)
    node[node < 0] = np.setdiff1d(np.arange(count), node)
    result.count[row] = count
    for name in ('node_id', 'position', 'velocity', 'mass', 'fixed'):
        target = getattr(result, name)[row]
        source = getattr(clean, name)[0]
        target[node] = source[:count]
        target[count:] = source[count:]
    face = result.face_id[row]
    hinge = result.hinge_id[row]
    seam = result.seam_id[row]
    result.faces[row] = node[clean.faces[0, face]]
    for name in ('boundary', 'plastic_stretch', 'previous', 'direction', 'reversal', 'damage'):
        getattr(result, name)[row] = getattr(clean, name)[0, face]
    result.active[row] = clean.active[0, hinge]
    result.rest_angle[row] = clean.rest_angle[0, hinge]
    result.hinges[row] = 0
    live = result.active[row]
    result.hinges[row, live] = node[clean.hinges[0, hinge[live]]]
    result.seam_edges[row] = node[clean.seam_edges[0, seam]]
    result.seam_active[row] = clean.seam_active[0, seam]
    result.seam_damage[row] = clean.seam_damage[0, seam]


def restore(model, target, dst_ids, source=None, src_ids=None):
    """Return a private snapshot. Omit source to reset; default to matching environment IDs.

    Preserve destination slot order for surviving identities within the new live
    prefix. New fans take free slots. Repeated sources and overlapping maps are safe.
    """
    keys = _ids(dst_ids)
    dst = _slots(_check_layout(model, target), keys)
    if len(np.unique(dst)) != len(dst) or (source is None and src_ids is not None):
        raise ValueError('invalid restore request')
    if source is not None:
        src = _slots(_check_layout(model, source), keys if src_ids is None else _ids(src_ids))
        if len(src) != len(dst):
            raise ValueError('mismatched environment counts')
    result = ClothBatch(*(value.copy() for value in target))
    for index, row in enumerate(dst):
        _verify(model, target, row)
        clean = create(model, [keys[index]]) if source is None else _read(model, source, src[index])
        _write(result, row, clean)
    return result


def loads(model, data, *, crease, seam, stitch_force=None):
    """Advance histories only. Material keyword arguments are shared in model order.

    Return (new batch, crease result, seam result), diagnostics in storage order.
    ``stitch_force(row, position, velocity, damage, active)``, when given, replaces the stitch damage
    advance of each row and returns a result of the same form.
    """
    ids = _check_layout(model, data)
    if not len(ids):
        raise ValueError('loads require at least one environment')
    _slots(ids, ids)
    result = ClothBatch(*(value.copy() for value in data))
    bends, stitches = [], []
    for row in range(len(ids)):
        _verify(model, data, row)
        section = slice(row, row + 1)
        vectors = data.position[section], data.velocity[section]
        hinge, stitch = data.hinge_id[row], data.seam_id[row]
        params = {key: np.broadcast_to(value, hinge.shape)[hinge] for key, value in crease.items()}
        bend = cloth_crease_history(*vectors, data.hinges[row], data.rest_angle[row], **params,
                                    fixed=data.fixed[row], active=data.active[row])
        params = {key: np.broadcast_to(value, (len(stitch), 3) if key == 'rest_gap' else stitch.shape)[stitch]
                  for key, value in seam.items()}
        if stitch_force is None:
            pair = advance(*vectors, data.seam_edges[row], model.coordinate[stitch], **params,
                           damage=data.seam_damage[row], active=data.seam_active[row])
        else:
            pair = stitch_force(row, *vectors, data.seam_damage[row], data.seam_active[row])
        result.rest_angle[row] = bend.rest_angle[0]
        result.seam_damage[row] = pair.damage[0]
        result.seam_active[row] &= ~pair.failed[0]
        bends.append(bend)
        stitches.append(pair)

    def stack(rows):
        return type(rows[0])(*(np.concatenate(field) for field in zip(*rows, strict=True)))

    return result, stack(bends), stack(stitches)
