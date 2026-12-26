"""Sealed ideal gas between a deformable closed shell and a separate piston."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.shape.pbd_connected_chambers.reference import _topology
from neuron_sim.pbd.shape.pbd_surface_volume.reference import _surface_geometry


class PistonChamberStep(NamedTuple):
    geometry_volume: np.ndarray
    swept_volume: np.ndarray
    volume: np.ndarray
    pressure: np.ndarray
    node_force: np.ndarray
    piston_force: np.ndarray
    surface_work: np.ndarray
    piston_work: np.ndarray
    internal_energy: np.ndarray
    valid: np.ndarray


def pbd_piston_chamber(position, next_position, inv_mass, triangles, face_chamber, chamber_piston,
                       piston_area, stroke, next_stroke, internal_energy, external_pressure,
                       valid, chamber_valid) -> PistonChamberStep:
    """Settle a prescribed step in SI units; return end state and end loads.

    Positions (E,P,3) describe the shell closed at the zero-stroke datum,
    never a cap displaced by the piston. Zero inverse mass (E,P) freezes a
    node but retains its load. Each triangle (F,3) belongs to one chamber
    via face_chamber (F,); chamber_piston (C,) selects a stroke column (E,S).
    Signed area, energy, external pressure and chamber_valid are (E,C).
    Positive area means increasing stroke intrudes: V = geometry - area*x.

    For sealed air (gamma=1.4), explicit work by the gas uses initial
    absolute pressure on each volume change, not the net pressure driving
    the loads. Pass the returned energy and accepted endpoints to the next
    call. Disabled, padded or nonphysical chambers preserve energy and give
    zero diagnostics and loads; do not advance their endpoints.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[2] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32/64 positions (E,P,3)')
    environments, particles = position.shape[:2]
    if (next_position.shape != position.shape or inv_mass.shape != position.shape[:2]
            or valid.shape != inv_mass.shape or valid.dtype != np.bool_):
        raise ValueError('expected matching particle positions, weights and boolean validity')
    if stroke.ndim != 2 or len(stroke) != environments or next_stroke.shape != stroke.shape:
        raise ValueError('expected stroke endpoints (E,S)')
    shape = internal_energy.shape
    if (len(shape) != 2 or shape[0] != environments or piston_area.shape != shape
            or external_pressure.shape != shape or chamber_valid.shape != shape or chamber_valid.dtype != np.bool_):
        raise ValueError('expected chamber fields (E,C) and boolean enable bits')
    if any(field.dtype != dtype for field in (next_position, inv_mass, piston_area, stroke, next_stroke,
                                               internal_energy, external_pressure)):
        raise TypeError('all floating fields must match position precision')
    chambers = shape[1]
    _topology(triangles, face_chamber, np.arange(chambers), particles, chambers, chambers)
    if (chamber_piston.shape != (chambers,) or chamber_piston.dtype.kind not in 'iu'
            or np.any(chamber_piston < 0) or np.any(chamber_piston >= stroke.shape[1])):
        raise ValueError('expected one piston index per chamber')

    geometry, swept, volume, pressure, surface_work, piston_work = np.zeros((6, *shape), dtype)
    energy = internal_energy.copy()
    node_force = np.zeros_like(position)
    piston_force = np.zeros_like(stroke)
    accepted = np.zeros(shape, bool)
    movable = np.where((inv_mass > 0)[..., None], next_position, position)
    usable = valid & np.isfinite(inv_mass) & (inv_mass >= 0)
    for chamber, piston in enumerate(chamber_piston):
        faces = triangles[face_chamber == chamber]
        nodes, inverse = np.unique(faces, return_inverse=True)
        local = inverse.reshape(faces.shape)
        area = piston_area[:, chamber]
        initial = internal_energy[:, chamber]
        back = external_pressure[:, chamber]
        start, end = stroke[:, piston], next_stroke[:, piston]
        active = chamber_valid[:, chamber] & usable[:, nodes].all(axis=1)
        active &= (area != 0) & (initial > 0) & (back >= 0)
        with np.errstate(all='ignore'):
            before, _ = _surface_geometry(position[:, nodes], local)
            after, gradient = _surface_geometry(movable[:, nodes], local)
            old_volume = before - area * start
            intrusion = area * end
            new_volume = after - intrusion
            old_pressure = .4 * initial / old_volume
            wall = old_pressure * (after - before)
            shaft = -old_pressure * area * (end - start)
            updated = initial - (wall + shaft)
            absolute = .4 * updated / new_volume
            net = absolute - back
            load = net[:, None, None] * gradient
            reaction = -net * area
        for value in (before, after, old_volume, new_volume, old_pressure, updated, absolute):
            active &= np.isfinite(value) & (value > 0)
        active &= np.isfinite(reaction) & np.isfinite(load).all(axis=(1, 2))
        accepted[:, chamber] = active
        for output, value in ((geometry, after), (swept, intrusion), (volume, new_volume), (pressure, absolute),
                              (energy, updated), (surface_work, wall), (piston_work, shaft)):
            output[active, chamber] = value[active]
        node_force[np.ix_(active, nodes)] += load[active]
        piston_force[active, piston] += reaction[active]
    return PistonChamberStep(geometry, swept, volume, pressure, node_force, piston_force,
                             surface_work, piston_work, energy, accepted)
