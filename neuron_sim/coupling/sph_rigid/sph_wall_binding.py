"""Static SPH wall attachments resolved against one entry's local slots."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import Ports, Route, bind_sph_rigid_ports

OPERATOR = Operator(
    name="sph_wall_binding",
    summary="Resolve static SPH wall attachments to one entry's local sample slots by stable identity.",
    reference=(),
    kernel=(),
    static=(),
    host=("Attachment", "WallPoint", "WallBinding", "bind_sph_wall"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Attachment:
    """Stable sample and body identities; point_id is local to the body."""

    env: int
    boundary_id: int
    body_id: int
    point_id: int
    local: tuple[float, float, float]


@dataclass(frozen=True)
class WallPoint:
    route: Route
    point_id: int
    fixed: bool


@dataclass(frozen=True, eq=False)
class WallBinding:
    ports: Ports
    points: tuple[WallPoint, ...]
    particle_id: np.ndarray
    valid: np.ndarray
    boundary_valid: np.ndarray
    boundary_local: np.ndarray
    wall_id: np.ndarray
    wall_body_id: np.ndarray
    fixed: np.ndarray
    pair: np.ndarray
    pair_valid: np.ndarray

    def exchange_inputs(self):
        """SPH/rigid exchange entry ports only. Fixed owners report loads but do not advance."""
        return dict(valid=self.valid, boundary_valid=self.boundary_valid, boundary_local=self.boundary_local,
                    wall_id=self.wall_id, wall_body_id=self.wall_body_id, fixed=self.fixed,
                    pair=self.pair, pair_valid=self.pair_valid)


def bind_sph_wall(frame, *, attachments, particle_id, valid, boundary_id, boundary_valid, body_id,
                  wall_id, wall_body_id, fixed, pair, pair_valid, dtype=np.float64):
    """Join live attachments to SPH/rigid port routes, checking both directions by identity.

    Fluid and boundary particles share an environment-local ID namespace.
    Supply exactly the active attachment set, with offsets from the body COM.
    fixed (E,R) classifies owners, not samples. Fresh (E,P,2) pair slots index
    fluid and sample rows respectively; repeated enabled pairs remain distinct.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError('expected float32 or float64')
    ports = bind_sph_rigid_ports(frame, boundary_id=boundary_id, boundary_valid=boundary_valid,
                                 body_id=body_id, wall_id=wall_id, wall_body_id=wall_body_id)
    nenv, nsample = np.shape(boundary_valid)

    def column(name, value, kinds, shape=None):
        array = np.array(value, copy=True)
        if (array.dtype.kind not in kinds or (shape is not None and array.shape != shape)
                or (shape is None and (array.ndim != 2 or len(array) != nenv))):
            raise ValueError(f'invalid {name} shape or dtype')
        array.setflags(write=False)
        return array

    valid = column('valid', valid, 'b')
    particle_id = column('particle_id', particle_id, 'iu', valid.shape)
    fixed = column('fixed', fixed, 'b', np.shape(body_id))
    boundary_valid = column('boundary_valid', boundary_valid, 'b')
    wall_id = column('wall_id', wall_id, 'iu')
    wall_body_id = column('wall_body_id', wall_body_id, 'iu')
    pair_valid = column('pair_valid', pair_valid, 'b')
    pair = column('pair', pair, 'iu', (*pair_valid.shape, 2))
    env, slot = np.nonzero(pair_valid)
    fluid, sample = pair[env, slot].T
    if (np.any(fluid < 0) or np.any(fluid >= valid.shape[1]) or np.any(sample < 0) or np.any(sample >= nsample)
            or not valid[env, fluid].all() or not boundary_valid[env, sample].all()):
        raise ValueError('invalid pair endpoint')

    by_sample = {}
    used = set()
    for item in attachments:
        ids = (item.env, item.boundary_id, item.body_id, item.point_id)
        if any(isinstance(key, bool) or not isinstance(key, (int, np.integer)) or key < 0 for key in ids):
            raise ValueError('invalid attachment identity')
        environment, sample_id, owner_id, point_id = map(int, ids)
        key = (environment, sample_id)
        point = (environment, owner_id, point_id)
        if key in by_sample or point in used:
            raise ValueError('duplicate attachment identity')
        by_sample[key] = item
        used.add(point)

    for env, mask in enumerate(valid):
        ids = particle_id[env, mask]
        if (np.any(ids < 0) or len(np.unique(ids)) != len(ids)
                or any((env, int(identity)) in by_sample for identity in ids)):
            raise ValueError('negative or duplicate particle identity')

    local = np.zeros((nenv, nsample, 3), dtype=dtype)
    points = []
    for route in ports.routes:
        item = by_sample.pop((route.env, route.boundary_id), None)
        if item is None or int(item.body_id) != route.body_id:
            raise ValueError('missing attachment or wrong reaction owner')
        offset = np.asarray(item.local)
        if offset.shape != (3,) or offset.dtype.kind not in 'iuf':
            raise ValueError('expected real local offset (3,)')
        with np.errstate(over='ignore'):
            local[route.env, route.sample] = offset
        points.append(WallPoint(route, int(item.point_id), bool(fixed[route.env, route.body])))
    if by_sample:
        raise ValueError('attachment without active boundary')
    if not np.isfinite(local).all():
        raise ValueError('nonfinite local offset')
    local.setflags(write=False)
    return WallBinding(ports, tuple(points), particle_id, valid, boundary_valid, local, wall_id,
                       wall_body_id, fixed, pair, pair_valid)
