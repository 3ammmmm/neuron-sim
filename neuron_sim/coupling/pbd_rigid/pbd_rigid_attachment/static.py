"""Host-side tables of the compliant material-to-body attachments: binding, sizes and packed inputs."""

from collections import namedtuple
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from neuron_sim.types import Binding

RigidAttachment = namedtuple('RigidAttachment', (
    'position velocity xpos xquat body_velocity omega material_anchor rigid_anchor multiplier '
    'response delta_multiplier correction translation rotation no_response'))
BINDING = Binding('pbd_rigid_attachment', (
    'timestep', 'position', 'predicted_position', 'inv_mass', 'valid', 'xpos', 'xquat', 'predicted_xpos',
    'predicted_xquat', 'body_inv_mass', 'inv_inertia', 'body_valid', 'weights', 'local_anchor', 'compliance',
    'constraint_valid'), RigidAttachment._fields)
_STATE = ('points', 'center', 'quat', 'multiplier')
_TRACE = BINDING.writes[9:]
_MASKS = ('valid', 'body_valid', 'constraint_valid', 'no_response')


@dataclass
class Spec:
    particles: int
    bodies: int
    bindings: tuple
    body_id: tuple
    width: int
    iterations: int
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _layouts(spec):
    particles, bodies, links = spec.particles, spec.bodies, max(1, len(spec.bindings))
    shapes = ((1, 1), (particles, 3), (particles, 3), (particles, 1), (particles, 1), (bodies, 3), (bodies, 4),
              (bodies, 3), (bodies, 4), (bodies, 1), (bodies, 9), (bodies, 1), (links, spec.width), (links, 3),
              (links, 1), (links, 1))
    return dict(zip(BINDING.reads, shapes, strict=True), points=(particles, 3), center=(bodies, 3), quat=(bodies, 4),
                multiplier=(links, 3), dynamic=(particles, 1), moving=(bodies, 1), spinning=(bodies, 1),
                active=(links, 1), alpha=(links, 1))


def bind(timestep, position, predicted_position, inv_mass, valid, xpos, xquat, predicted_xpos, predicted_xquat,
         body_inv_mass, inv_inertia, body_valid, bindings, weights, body_id, local_anchor, compliance,
         constraint_valid, iterations):
    inputs = locals()
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if bindings.ndim != 2 or not bindings.shape[1] or body_id.shape != (len(bindings),):
        raise ValueError('expected (C,N) bindings and (C,) body_id')
    count, particles, _ = position.shape
    bodies, links, width = xpos.shape[1], *bindings.shape
    if not count or not particles or not bodies:
        raise ValueError('expected nonempty environments, particles and bodies')
    for indices, size in ((bindings, particles), (body_id, bodies)):
        if indices.dtype.kind not in 'iu' or ((indices < 0) | (indices >= size)).any():
            raise ValueError('expected in-range integer indices')
    spec = Spec(particles, bodies, tuple(map(tuple, bindings.tolist())), tuple(body_id.tolist()),
                width, int(iterations))
    data = SimpleNamespace(nenv=count, dtype=np.float32, timestep=np.broadcast_to(dt, (count,)))
    for name, (rows, columns) in _layouts(spec).items():
        if name not in BINDING.reads[1:]:
            continue
        value = inputs[name]
        link_field = name in ('weights', 'local_anchor', 'compliance', 'constraint_valid')
        tail = (3, 3) if name == 'inv_inertia' else ((columns,) if columns > 1 or name == 'weights' else ())
        if value.shape != (count, links if link_field else rows, *tail):
            raise ValueError(f'invalid shape: {name}')
        if value.dtype != (np.bool_ if name in _MASKS else np.float32):
            raise TypeError(f'expected float32 fields and boolean masks: {name}')
        setattr(data, name, np.zeros((count, 1, *tail), value.dtype) if link_field and not links else value)
    enabled = constraint_valid & valid[:, bindings].all(axis=-1) & body_valid[:, body_id]
    for values in (inv_mass[valid], body_inv_mass[body_valid], compliance[enabled]):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('expected finite nonnegative inverse masses and compliance')
    bary = weights[enabled]
    if (any(len(set(nodes)) != width for nodes in bindings[enabled.any(axis=0)])
            or not np.isfinite(local_anchor[enabled]).all() or not np.isfinite(bary).all()
            or ((bary < 0) | (bary > 1)).any()
            or (abs(bary.sum(axis=1) - 1) > width * np.finfo(np.float32).eps).any()):
        raise ValueError('expected distinct nodes, finite anchors and normalized weights')
    return spec, data
