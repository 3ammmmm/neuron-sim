# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Batched fixed and spatial tendon lengths and Jacobians."""

import numpy as np

from neuron_sim.rigid.tendons.tendon.static import BINDING as BINDING
from neuron_sim.rigid.tendons.tendon.static import chain_indices, geom_indices, indices, path_slots, site_dof_mask, spool_indices
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.tendons import tendon_path_output as _tendon_path_output
from neuron_sim.rigid.tendons.tendon_wrap import reference as _tendon_wrap
from neuron_sim.types import Data, EnableBit, Model


def _direction_and_length(delta):
    length = _math.norm(delta) if delta.dtype == np.float64 else np.hypot.reduce(delta, axis=-1)
    tiny = length < 1e-15
    inverse_length = np.reciprocal(np.where(tiny, 1, length))
    direction = delta * inverse_length[..., None]
    fallback = np.array([1, 0, 0], dtype=delta.dtype)
    return np.where(tiny[..., None], fallback, direction), length


def run(m: Model, d: Data) -> Data:
    """Compute mj_tendon without mutating its inputs."""
    m = m.cast(d.dtype)
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("tendon: enableflags SLEEP (awake-tendon filtering)")
    fixed, site = indices(m)
    sites, pulleys, singles, chains, spools = path_slots(m)
    path = _tendon_path_output.PathOutput(m, d, sites, pulleys)
    length = np.zeros((d.nenv, m.ntendon), dtype=d.dtype)
    moment = np.zeros((d.nenv, m.ntendon, m.nv), dtype=d.dtype)
    tendon, qpos, dof, coef = fixed
    np.add.at(length.T, tendon, (d.qpos[:, qpos] * coef).T)
    np.add.at(moment.transpose(1, 2, 0), (tendon, dof), np.broadcast_to(coef[:, None], (coef.size, d.nenv)))

    tendon, site0, site1, divisor = site
    if tendon.size:
        pnt0, pnt1 = d.site_xpos[:, site0], d.site_xpos[:, site1]
        direction, distance = _direction_and_length(pnt1 - pnt0)
        body0, body1 = m.site_bodyid[site0], m.site_bodyid[site1]
        jac0, _ = _support.jac(m, d, pnt0, body0)
        jac1, _ = _support.jac(m, d, pnt1, body1)
        jacdif = jac1 - jac0
        contribution = jacdif[..., 0] * direction[..., 0, None]
        contribution += jacdif[..., 1] * direction[..., 1, None]
        contribution += jacdif[..., 2] * direction[..., 2, None]
        contribution = np.where(site_dof_mask(m)[None], contribution, 0)
        np.add.at(length.T, tendon, (distance / divisor).T)
        np.add.at(moment.swapaxes(0, 1), tendon, (contribution / divisor[None, :, None]).swapaxes(0, 1))
    tendon, site0, site1, geom, side, sphere, divisor, direct_mask, mask0, mask1 = geom_indices(m)
    if tendon.size:
        point0, point1 = d.site_xpos[:, site0], d.site_xpos[:, site1]
        arc, wrap0, wrap1 = _tendon_wrap.wrap(
            point0, point1, d.geom_xpos[:, geom], d.geom_xmat[:, geom], m.geom_size[geom, 0],
            d.site_xpos[:, np.maximum(side, 0)], side >= 0, sphere)
        path.contacts(singles, geom, arc >= 0, wrap0, wrap1)
        direct_length, direct_moment = _length_moment(
            m, d, point0, point1, m.site_bodyid[site0], m.site_bodyid[site1], direct_mask)
        length0, moment0 = _length_moment(
            m, d, point0, wrap0, m.site_bodyid[site0], m.geom_bodyid[geom], mask0)
        length1, moment1 = _length_moment(
            m, d, wrap1, point1, m.geom_bodyid[geom], m.site_bodyid[site1], mask1)
        distance = np.where(arc < 0, direct_length, length0 + arc + length1)
        contribution = np.where((arc < 0)[..., None], direct_moment, moment0 + moment1)
        np.add.at(length.T, tendon, (distance / divisor).T)
        np.add.at(moment.swapaxes(0, 1), tendon, (contribution / divisor[None, :, None]).swapaxes(0, 1))
    for slots, routes in ((chains, chain_indices(m)), (spools, spool_indices(m))):
        for slot, (tendon, divisor, *route) in zip(slots, routes, strict=True):
            distance, contribution = _tendon_path_output.chain_segment(m, d, path, slot, *route)
            length[:, tendon] += distance / divisor
            moment[:, tendon] += contribution / divisor
    return d.replace(ten_length=length, ten_J=moment, **path.fields(m))


def _length_moment(m, d, point0, point1, body0, body1, mask):
    direction, distance = _direction_and_length(point1 - point0)
    jac0, _ = _support.jac(m, d, point0, body0)
    jac1, _ = _support.jac(m, d, point1, body1)
    difference = jac1 - jac0
    contribution = difference[..., 0] * direction[..., 0, None]
    contribution += difference[..., 1] * direction[..., 1, None]
    contribution += difference[..., 2] * direction[..., 2, None]
    return distance, np.where(mask[None], contribution, 0)
