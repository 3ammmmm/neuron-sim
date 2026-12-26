"""Generalized Maxwell edges, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, merge, quarantine


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, history, device, **constants):
    """Run pbd_axial_relaxation from the carried dashpot extensions; returns position, velocity and history.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity or inverse mass, or a non-finite carried extension on an active edge, keeps its position,
    velocity and history for the step; so does one whose new history comes out non-finite. One
    diverged environment therefore never writes NaN into the carried history or stops the others.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'history': history}
    endpoints = np.asarray(constants['endpoints'])
    active = np.broadcast_to(np.asarray(constants['constraint_valid'], bool), history.shape[:2])
    active = active & np.asarray(valid, bool)[:, endpoints].all(axis=-1)
    keep = finite_rows(valid, position, original_position, velocity, inv_mass) & finite_rows(active, history)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return {'position': position, 'velocity': velocity, 'history': history}
    valid, clean = quarantine(keep, valid, position=position, original_position=original_position,
                              velocity=velocity, inv_mass=inv_mass, history=history)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    result = ops.run('pbd_axial_relaxation', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=clean['inv_mass'], valid=valid, history=clean['history'], device=device, **constants)
    stepped &= finite_rows(active, np.asarray(result.history))
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity),
            'history': merge(stepped, history, result.history)}
