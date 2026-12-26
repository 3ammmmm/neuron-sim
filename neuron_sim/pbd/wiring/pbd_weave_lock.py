"""Warp-weft angle limits of woven cloth as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, guard, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, material, directions,
        lower, upper, compliance, triangles, constraint_valid, iterations):
    """Run ``pbd_weave_lock`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped; an environment with a non-finite node position, velocity or inverse mass keeps its
    state for the step.
    Constants, as ``pbd_weave_lock`` takes them:
    ``triangles`` ``(nface, 3)``; ``material`` ``(nenv, nface, 3, 2)`` UV charts; ``directions``
    ``(nenv, nface, 2, 2)`` yarn pairs; ``lower``, ``upper`` (radians) and ``constraint_valid`` ``(nenv, nface)``;
    ``compliance`` ``(nenv, nface, 2)``; ``iterations`` rounds.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    if not stepped.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, nodes['position'], nodes['original_position'])
    result = ops.run('pbd_weave_lock', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=nodes['inv_mass'], material=material, directions=directions, lower=lower,
                     upper=upper, compliance=compliance, triangles=triangles, constraint_valid=constraint_valid,
                     iterations=iterations, valid=valid, device=device)
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity)}
