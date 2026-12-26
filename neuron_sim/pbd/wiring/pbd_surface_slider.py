"""Points sliding on a triangle surface, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, merge, quarantine


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, face, weights, device, *,
          constraint_valid, **constants):
    """Run pbd_surface_slider from the carried faces and weights; returns position, velocity and the new ones.

    A slider whose carried face is -1 (it left the surface or was never placed) is off until
    ``Solver.write`` gives it a face and weights again.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity or inverse mass, or non-finite carried weights on a placed slider, keeps its position,
    velocity, faces and weights for the step; so does one whose new weights come out non-finite. One
    diverged environment therefore never writes NaN into the carried weights or stops the others.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'face': face, 'weights': weights}
    points = np.asarray(constants['points'])
    placed = constraint_valid & (face >= 0) & np.asarray(valid, bool)[:, points]
    keep = finite_rows(valid, position, original_position, velocity, inv_mass) & finite_rows(placed, weights)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return {'position': position, 'velocity': velocity, 'face': face, 'weights': weights}
    valid, clean = quarantine(keep, valid, position=position, original_position=original_position,
                              velocity=velocity, inv_mass=inv_mass, weights=weights)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    result = ops.run('pbd_surface_slider', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=clean['inv_mass'], valid=valid, face=face, weights=clean['weights'],
                     constraint_valid=constraint_valid & (face >= 0), device=device, **constants)
    stepped &= np.isfinite(np.asarray(result.weights)).reshape(len(stepped), -1).all(axis=1)
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity),
            'face': merge(stepped, face, result.face),
            'weights': merge(stepped, weights, result.weights)}
