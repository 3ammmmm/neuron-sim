"""One integrated crease per environment, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, merge, quarantine


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, angle, angle_valid, device,
          **constants):
    """Run pbd_crease_strip from the carried continuous hinge angles; returns position, velocity and the angles.

    Environments whose ``angle_valid`` is false start without previous angles. When both kinds are
    enabled, the operator runs once with and once without them and each environment keeps its own.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity or inverse mass, or a non-finite carried angle it would start from, keeps its position,
    velocity and angles for the step; so does one whose new angles come out non-finite. One diverged
    environment therefore never writes NaN into the carried angles or stops the others.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'angle': angle, 'angle_valid': angle_valid}
    hinges = np.asarray(constants['hinges'])
    live = np.broadcast_to(np.asarray(constants['constraint_valid'], bool), angle.shape)
    live = live & np.asarray(valid, bool)[:, hinges].all(axis=-1)
    keep = finite_rows(valid, position, original_position, velocity, inv_mass)
    keep &= finite_rows(live & np.asarray(angle_valid, bool)[:, None], angle)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return {'position': position, 'velocity': velocity, 'angle': angle, 'angle_valid': angle_valid}
    valid, clean = quarantine(keep, valid, position=position, original_position=original_position,
                              velocity=velocity, inv_mass=inv_mass, angle=angle)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])

    def run(previous):
        return ops.run('pbd_crease_strip', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                       inv_mass=clean['inv_mass'], valid=valid, previous_angle=previous, device=device, **constants)

    # Only the environments with ``angle_valid`` start from their carried angles; the others read zeros.
    previous = np.where(np.asarray(angle_valid, bool)[:, None], clean['angle'], 0)
    known = angle_valid[stepped]
    if known.all():
        result = run(previous)
        fields = result.position, result.velocity, result.angle
    elif not known.any():
        result = run(None)
        fields = result.position, result.velocity, result.angle
    else:
        fresh, kept = run(None), run(previous)
        fields = tuple(merge(angle_valid, getattr(fresh, name), getattr(kept, name))
                       for name in ('position', 'velocity', 'angle'))
    moved, speed, turned = fields
    stepped &= finite_rows(live, np.asarray(turned))
    return {'position': merge(stepped, position, moved), 'velocity': merge(stepped, velocity, speed),
            'angle': merge(stepped, angle, turned), 'angle_valid': angle_valid | stepped}
