"""Isometric (cotangent-stencil) hinge bending as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, rest_position,
        compliance, hinges, constraint_valid, iterations):
    """Run ``pbd_isometric_bend`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped.
    Constants, as ``pbd_isometric_bend`` takes them:
    ``rest_position`` ``(nenv, nnode, 3)`` reference shape; ``hinges`` ``(nhinge, 4)``; ``compliance`` and
    ``constraint_valid`` ``(nenv, nhinge)``; ``iterations`` Jacobi rounds.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_isometric_bend', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, rest_position=rest_position, compliance=compliance, hinges=hinges,
                     constraint_valid=constraint_valid, iterations=iterations, valid=valid, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
