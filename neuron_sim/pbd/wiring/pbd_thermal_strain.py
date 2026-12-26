"""Thermal expansion of distance rest lengths, projected as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import guard, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, temperature, rest_length,
          device, **constants):
    """Run pbd_thermal_strain from the start of the step to the advance's positions; returns position and velocity.

    An environment with a non-finite node position, velocity or inverse mass keeps its state for the step.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'position': position, 'velocity': velocity}
    result = ops.run('pbd_thermal_strain', timestep=timestep.reshape(-1)[0], position=nodes['original_position'],
                     predicted_position=nodes['position'], inv_mass=nodes['inv_mass'], valid=valid,
                     temperature=temperature, rest_length=rest_length, device=device, **constants)
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity)}
