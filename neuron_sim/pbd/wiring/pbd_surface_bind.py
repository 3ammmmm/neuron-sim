"""Attaches nodes to barycentric points of moving triangles as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, weights, compliance,
        bindings, constraint_valid, iterations):
    """Run ``pbd_surface_bind`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped.
    Constants, as ``pbd_surface_bind`` takes them: ``bindings`` ``(C, 4)`` node indices, the bound node
    then the three face vertices; ``weights`` ``(nenv, C, 3)`` barycentric coordinates; ``compliance`` and
    ``constraint_valid`` ``(nenv, C)``; ``iterations`` sweeps.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    real = position.dtype if device == 'reference' else np.dtype(np.float32)
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_surface_bind', timestep=real.type(step), position=start.astype(real),
                     velocity=carry.astype(real), acceleration=acceleration.astype(real),
                     inv_mass=inv_mass.astype(real), weights=np.asarray(weights, real),
                     compliance=np.asarray(compliance, real), bindings=np.asarray(bindings), valid=valid,
                     constraint_valid=np.asarray(constraint_valid, bool), iterations=iterations, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
