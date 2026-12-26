"""Signed dihedral bending on hinges as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, rest_angle, hinges,
        constraint_valid, iterations):
    """Run ``pbd_dihedral`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped.
    Constants, as ``pbd_dihedral`` takes them:
    ``hinges`` ``(nhinge, 4)`` node indices A, B, C, D of the plan joining ABC and BAD; ``rest_angle``
    (radians) and ``constraint_valid`` broadcast to ``(nenv, nhinge)``; ``iterations`` Jacobi rounds.
    The operator takes rest angles of exactly that shape in the step precision, so they are cast and broadcast
    here (a value already in that form is passed as it is).
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    hinges = np.asarray(hinges)
    shape = (len(position), len(hinges))
    rest_angle = np.asarray(rest_angle, position.dtype)
    if rest_angle.shape != shape:
        rest_angle = np.ascontiguousarray(np.broadcast_to(rest_angle, shape))
    constraint_valid = np.asarray(constraint_valid)
    if constraint_valid.shape != shape:
        constraint_valid = np.ascontiguousarray(np.broadcast_to(constraint_valid, shape))
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_dihedral', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, rest_angle=rest_angle, hinges=hinges, constraint_valid=constraint_valid,
                     iterations=iterations, valid=valid, device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
