"""Exchange loads at tetrahedral material points and rigid COM-relative anchors."""

import numpy as np

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.static import BINDING as BINDING
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.static import ExchangeData, validate
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface
from neuron_sim.types import Model, Option


def bind(reference, tets, points, candidates, body_id, local_anchor, nbody, *,
         node_id=None, element_id=None, link_id=None) -> Model:
    """Freeze reference ownership in slot order. IDs label slots, never index arrays.

    tets, candidates and body_id address node, element and body slots respectively.
    Rebind after a topology change, not after deformation or link switching.
    """
    nlink = len(points)
    if isinstance(nbody, bool) or not isinstance(nbody, (int, np.integer)) or nbody < 0:
        raise ValueError('expected nonnegative body count')
    if body_id.shape != (nlink,) or body_id.dtype.kind not in 'iu':
        raise ValueError('expected one integer body slot per link')
    if np.any(body_id < 0) or np.any(body_id >= nbody):
        raise IndexError('body slot out of range')
    if local_anchor.shape != points.shape or not np.isfinite(local_anchor).all():
        raise ValueError('expected finite local anchors per point')
    if local_anchor.dtype != reference.dtype:
        raise TypeError('local anchors and reference must share precision')

    def identities(values, count):
        if values is None:
            return np.arange(count, dtype=np.int64)
        if (values.shape != (count,) or values.dtype.kind != 'i' or np.any(values < 0)
                or len(np.unique(values)) != count):
            raise ValueError('expected unique nonnegative integer identities')
        return values.astype(np.int64)

    empty = np.empty((0, *reference.shape), reference.dtype)
    embedded = fem_embedded_surface(reference, tets, points, candidates, empty, empty,
                                    np.empty((0, nlink, 3), reference.dtype))
    sizes = dict(nnode=len(reference), ntet=len(tets), nbody=nbody, nlink=nlink)
    arrays = dict(node_id=identities(node_id, len(reference)), element_id=identities(element_id, len(tets)),
                  link_id=identities(link_id, nlink), tets=tets, owner=embedded.owner, weights=embedded.weights,
                  body_id=body_id, local_anchor=local_anchor)
    return Model(Option(), sizes, arrays, {}, reference.dtype)


def run(model, data) -> ExchangeData:
    """Replace link loads, without integrating or adding external forces.

    World velocities include prescribed motion at supports. Supply unit wxyz
    quaternions and include immobile bodies in body_fixed. Reactions cancel
    only the exchange share; do not add them back as another applied load.
    Disabled links retain endpoint diagnostics but have active_id -1.
    """
    validate(model, data)
    bound = model.owner >= 0
    nodes = model.tets[model.owner[bound]]
    weights = model.weights[bound, :, None]

    def gather(field):
        result = np.zeros((data.nenv, model.nlink, 3), data.dtype)
        result[:, bound] = (field[:, nodes] * weights).sum(axis=2)
        return result

    point_position = gather(data.position)
    point_velocity = gather(data.velocity)
    bodies = model.body_id
    arm = _math.rotate(model.local_anchor, data.xquat[:, bodies])
    anchor_position = data.xpos[:, bodies] + arm
    anchor_velocity = data.body_velocity[:, bodies] + np.cross(data.omega[:, bodies], arm)
    enabled = data.active & bound
    spring = data.stiffness[..., None] * (anchor_position - point_position)
    drag = data.damping[..., None] * (anchor_velocity - point_velocity)
    point_force = np.where(enabled[..., None], spring + drag, 0)

    node_force = np.zeros_like(data.position)
    body_force = np.zeros_like(data.xpos)
    body_torque = np.zeros_like(data.xpos)
    env, link = np.nonzero(enabled)
    load = point_force[env, link]
    targets = model.tets[model.owner[link]]
    np.add.at(node_force, (env[:, None], targets), model.weights[link, :, None] * load[:, None])
    np.add.at(body_force, (env, bodies[link]), -load)
    np.add.at(body_torque, (env, bodies[link]), np.cross(arm[env, link], -load))
    return data.replace(
        active_id=np.where(enabled, model.link_id, -1), point_position=point_position, point_velocity=point_velocity,
        anchor_position=anchor_position, anchor_velocity=anchor_velocity, point_force=point_force,
        node_force=node_force, body_force=body_force, body_torque=body_torque,
        node_reaction=np.where(data.fixed[..., None], -node_force, 0),
        body_reaction=np.where(data.body_fixed[..., None], -body_force, 0),
        torque_reaction=np.where(data.body_fixed[..., None], -body_torque, 0),
    )
