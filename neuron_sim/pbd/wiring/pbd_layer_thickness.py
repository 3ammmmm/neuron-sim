"""Signed thickness between two bound triangle layers as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, weights, thickness,
        compliance, bindings, constraint_valid, iterations):
    """Run ``pbd_layer_thickness`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped.
    Constants, as ``pbd_layer_thickness`` takes them:
    ``bindings`` ``(nbind, 2, 3)`` node indices of the reference and opposite face; ``weights``
    ``(nenv, nbind, 2, 3)`` barycentric samples; ``thickness``, ``compliance`` and ``constraint_valid``
    ``(nenv, nbind)``; ``iterations`` rounds.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_layer_thickness', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, weights=weights, thickness=thickness, compliance=compliance,
                     bindings=bindings, constraint_valid=constraint_valid, iterations=iterations, valid=valid,
                     device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
