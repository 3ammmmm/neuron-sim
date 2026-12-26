# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Build the opposing edges of each active pyramidal contact."""

import numpy as np

from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import BINDING, tables
from neuron_sim.primitives.support.reference import jac
from neuron_sim.types import Data, Model


def _directions(m, d, slots, candidates, geoms, bodies, weight):
    selected = d.contact_cand[:, slots]
    points = d.contact_pos[:, slots]
    gather = len(slots) != len(candidates) or np.any((selected >= 0) & (selected != candidates))
    if gather:
        local = np.searchsorted(candidates, selected)
        expanded = np.zeros((d.nenv, len(candidates) + 1, 3), dtype=points.dtype)
        expanded[np.arange(d.nenv)[:, None], np.where(selected >= 0, local, -1)] = points
        points = expanded[:, :-1]
    first_p, first_r = jac(m, d, points, bodies[:, 0])
    second_p, second_r = jac(m, d, points, bodies[:, 1])
    linear, angular = second_p - first_p, second_r - first_r
    first_geom = geoms[:, 0]
    if gather:
        linear = np.take_along_axis(linear, local[..., None, None], axis=1)
        angular = np.take_along_axis(angular, local[..., None, None], axis=1)
        first_geom, weight = first_geom[local], weight[local]
    frame = np.where((d.contact_geom[:, slots, 0] == first_geom)[..., None, None],
                     d.contact_frame[:, slots], -d.contact_frame[:, slots])
    return frame, linear.swapaxes(-1, -2), angular.swapaxes(-1, -2), weight


def run(m: Model, d: Data) -> Data:
    groups = tables(m)
    if not groups:
        return d
    out = {name: getattr(d, name).copy() for name in BINDING.writes}
    for dim, slots, candidates, rows, geoms, bodies, weight in groups:
        frame, linear, angular, weight = _directions(m, d, slots, candidates, geoms, bodies, weight)
        directions = frame @ linear
        if dim > 3:
            directions = np.concatenate((directions, frame[..., :dim-3, :] @ angular), axis=2)
        friction = d.contact_friction[:, slots, :dim-1]
        edges = directions[..., 1:, :] * friction[..., None]
        normal = directions[..., :1, :]
        jacobian = np.stack((normal + edges, normal - edges), axis=3).reshape(d.nenv, *rows.shape, m.nv)
        dist = d.contact_dist[:, slots]
        margin = d.contact_includemargin[:, slots]
        pos = dist - margin
        active = (pos < 0) & (d.contact_cand[:, slots] >= 0)
        mu2 = friction[..., 0] ** 2
        invweight = (weight + mu2 * weight) * (2 * mu2) / m.opt.impratio
        out['efc_J'][:, rows] = np.where(active[..., None, None], jacobian, 0)
        out['efc_active'][:, rows] = active[..., None]
        out['efc_frictionloss'][:, rows] = 0
        for name, value in (('pos', dist), ('pos_imp', pos), ('margin', margin), ('invweight', invweight)):
            out['efc_' + name][:, rows] = np.where(active, value, 0)[..., None]
        for name in ('solref', 'solimp'):
            value = getattr(d, 'contact_' + name)[:, slots]
            out['efc_' + name][:, rows] = np.where(active[..., None], value, 0)[:, :, None, :]
    return d.replace(**out)
