"""Coupled warp and weft stretch of woven cloth as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, material, direction,
        tension_compliance, compression_compliance, cross_compliance, triangles, constraint_valid, iterations):
    """Run ``pbd_woven_response`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped; an environment with a non-finite node position, velocity or inverse mass keeps its
    state for the step.
    Constants, as ``pbd_woven_response`` takes them:
    ``triangles`` ``(nface, 3)``; ``material`` ``(nenv, nface, 3, 2)`` UV charts; ``direction``
    ``(nenv, nface, 2, 2)``; ``tension_compliance`` and ``compression_compliance`` ``(nenv, nface, 2)``;
    ``cross_compliance`` and ``constraint_valid`` ``(nenv, nface)``; ``iterations`` rounds.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, nodes['position'], nodes['original_position'])
    result = ops.run('pbd_woven_response', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=nodes['inv_mass'], material=material, direction=direction,
                     tension_compliance=tension_compliance, compression_compliance=compression_compliance,
                     cross_compliance=cross_compliance, triangles=triangles, constraint_valid=constraint_valid,
                     iterations=iterations, valid=valid, device=device)
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity)}
