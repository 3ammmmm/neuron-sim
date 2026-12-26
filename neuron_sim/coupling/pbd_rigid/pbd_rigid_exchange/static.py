"""Ordered exchange ports for predicted PBD nodes and maximal-coordinate bodies."""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import static as joint
from neuron_sim.types import Binding

STAGES = ()


class History(NamedTuple):
    """Completed step, with material weights ordered by persistent node ID."""

    link_id: np.ndarray
    generation: np.ndarray
    node_id: np.ndarray
    rigid_id: np.ndarray
    weights: np.ndarray
    local_anchor: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class Exchange(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    body_velocity: np.ndarray
    omega: np.ndarray
    material_anchor: np.ndarray
    rigid_anchor: np.ndarray
    multiplier: np.ndarray
    response: np.ndarray
    delta_multiplier: np.ndarray
    correction: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    no_response: np.ndarray
    active: np.ndarray
    multiplier_history: np.ndarray
    claimed_slot: np.ndarray
    previous_multiplier: np.ndarray
    history: History


BINDING = Binding(
    'pbd_rigid_exchange',
    ('timestep', 'position', 'predicted_position', 'inv_mass', 'valid', 'xpos', 'xquat', 'predicted_xpos',
     'predicted_xquat', 'body_inv_mass', 'inv_inertia', 'body_valid', 'bindings', 'weights', 'body_id',
     'local_anchor', 'compliance', 'constraint_valid', 'iterations', 'node_id', 'rigid_id', 'link_id',
     'generation', 'history'),
    Exchange._fields,
)


@dataclass(frozen=True)
class Spec:
    particles: int
    bodies: int
    links: int
    width: int
    iterations: int
    old_slots: int
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]

    @property
    def bindings(self):
        return (tuple(range(self.width)),) * self.links


def _words(values):
    """Transport each identity as four exactly representable little-endian digits."""
    return np.ascontiguousarray(values, dtype='<u8').view('<u2').reshape(*values.shape, 4).astype(np.float32)


def _unpack(words, dtype):
    return np.ascontiguousarray(words, dtype='<u2').view('<u8').reshape(words.shape[:-1]).astype(dtype)


def _ids(values, shape, unique=False):
    if values.shape != shape or values.dtype.kind not in 'iu' or (values < 0).any():
        raise ValueError('invalid identity table')
    if unique and len(np.unique(values)) != values.size:
        raise ValueError('duplicate identity')


def _pack_old(old, count, width, capacity):
    packed = np.zeros((count, capacity, 20 + 5 * width), np.float32)
    if old is None:
        return packed
    slots = len(old.link_id)
    shape = (count, slots)
    _ids(old.link_id, (slots,), True)
    _ids(old.rigid_id, (slots,))
    _ids(old.generation, shape)
    if old.node_id.ndim != 2 or not old.node_id.shape[1]:
        raise ValueError('invalid history node table')
    ends = old.node_id.shape[1]
    _ids(old.node_id, (slots, ends))
    if old.valid.shape != shape or old.valid.dtype != np.bool_:
        raise ValueError('invalid history mask')
    for value, tail in ((old.weights, (ends,)), (old.local_anchor, (3,)), (old.compliance, ()), (old.multiplier, (3,))):
        if value.shape != shape + tail or value.dtype != np.float32 or not np.isfinite(value[old.valid]).all():
            raise ValueError('invalid history field')
    if ends == width:
        nodes = np.broadcast_to(_words(old.node_id), (*shape, width, 4))
        pairs = np.concatenate((nodes, old.weights[..., None]), axis=-1)
        packed[:, :slots] = np.concatenate((np.broadcast_to(_words(old.link_id), (*shape, 4)),
            _words(old.generation), np.broadcast_to(_words(old.rigid_id), (*shape, 4)),
            pairs.reshape(*shape, 5 * width), old.local_anchor, old.compliance[..., None],
            old.valid[..., None], old.multiplier), axis=-1)
    return packed


def bind(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos,
         predicted_xquat, body_inv_mass, inv_inertia, body_valid, bindings, weights, body_id,
         local_anchor, compliance, constraint_valid, iterations, node_id, rigid_id, link_id,
         generation, history=None):
    model, data = joint.bind(timestep, position, predicted_position, inv_mass, valid, xpos, xquat,
                             predicted_xpos, predicted_xquat, body_inv_mass, inv_inertia, body_valid,
                             bindings, weights, body_id, local_anchor, compliance, constraint_valid, iterations)
    count, links, width = data.nenv, len(bindings), model.width
    _ids(node_id, (model.particles,), True)
    _ids(rigid_id, (model.bodies,), True)
    _ids(link_id, (links,), True)
    _ids(generation, (count, links))
    capacity = max(1, links, 0 if history is None else len(history.link_id))
    data.old = _pack_old(history, count, width, capacity)
    data.routes = np.zeros((count, max(1, links), width + 1), np.float32)
    data.routes[:, :links, :width] = bindings
    data.routes[:, :links, width] = body_id
    data.identity = np.zeros((count, max(1, links), 8), np.float32)
    data.identity[:, :links, :4] = _words(link_id)
    data.identity[:, :links, 4:] = _words(generation)
    data.node_id = np.broadcast_to(_words(node_id), (count, model.particles, 4))
    data.rigid_id = np.broadcast_to(_words(rigid_id), (count, model.bodies, 4))
    data.id_types = node_id.dtype, rigid_id.dtype
    data.link_id, data.generation = link_id, generation
    return Spec(model.particles, model.bodies, links, width, model.iterations, capacity), data
