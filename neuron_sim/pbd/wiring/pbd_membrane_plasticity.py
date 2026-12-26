"""Plastic flow and failure of membrane faces, projected as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, rest, dissipation, failed,
          device, **constants):
    """Run pbd_membrane_plasticity from the carried face history; returns position, velocity and the new history."""
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'rest': rest, 'dissipation': dissipation,
                'failed': failed}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_membrane_plasticity', timestep=step, position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, valid=valid, rest=rest, dissipation=dissipation,
                     failed=failed, device=device, **constants)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity),
            'rest': merge(enabled, rest, result.rest),
            'dissipation': merge(enabled, dissipation, result.dissipation),
            'failed': merge(enabled, failed, result.failed)}
