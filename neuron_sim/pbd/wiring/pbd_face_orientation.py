"""Lower bound on signed projected triangle area as one more constraint of the PBD step just taken."""

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, reference_normal,
        min_area, compliance, triangles, constraint_valid, iterations):
    """Run ``pbd_face_orientation`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped.
    Constants, as ``pbd_face_orientation`` takes them:
    ``triangles`` ``(nface, 3)``; ``reference_normal`` ``(nenv, nface, 3)``; ``min_area``, ``compliance`` and
    ``constraint_valid`` ``(nenv, nface)``; ``iterations`` Jacobi rounds.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    result = ops.run('pbd_face_orientation', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=inv_mass, reference_normal=reference_normal, min_area=min_area, compliance=compliance,
                     triangles=triangles, constraint_valid=constraint_valid, iterations=iterations, valid=valid,
                     device=device)
    return {'position': merge(enabled, position, result.position),
            'velocity': merge(enabled, velocity, result.velocity)}
