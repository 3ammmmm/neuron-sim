"""Tension-only surface fibers as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, *, material, direction,
        compliance, triangles, constraint_valid, iterations):
    """Run ``pbd_surface_fiber`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped. On a device the kernel is built for ``triangles`` and ``iterations`` and launched
    port by port (it has no array-level entry); on ``trainium`` that launch path is not verified on Trainium.
    Constants, as ``pbd_surface_fiber`` takes them:
    ``triangles`` ``(nface, 3)``; ``material`` ``(nenv, nface, 3, 2)`` UV charts; ``direction``
    ``(nenv, nface, 2)``; ``compliance`` and ``constraint_valid`` ``(nenv, nface)``; ``iterations`` rounds.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    if device == 'reference':
        result = ops.run('pbd_surface_fiber', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, material=material, direction=direction,
                         compliance=compliance, triangles=triangles, valid=valid, constraint_valid=constraint_valid,
                         iterations=iterations, device=device)
        moved, sped = result.position, result.velocity
    else:
        moved, sped = _launch(step, start, carry, acceleration, inv_mass, material, direction, compliance, triangles,
                              valid, constraint_valid, iterations, device)
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, sped)}


def _launch(step, position, velocity, acceleration, inv_mass, material, direction, compliance, triangles, valid,
            constraint_valid, iterations, device):
    """The kernel has no array-level entry: build it for the plan's triangles and launch it port by port."""
    kernel_role = ops.locate('pbd_surface_fiber', 'kernel')
    kernel = ops.build('pbd_surface_fiber', kernel_role.FiberModel(position.shape[1], triangles, int(iterations)))
    tiles = ops.launch(kernel, device=device, timestep=np.full(len(position), step), position=position,
                       velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, material=material,
                       direction=direction, compliance=compliance, valid=valid, constraint_valid=constraint_valid)
    return tiles['position'], tiles['velocity']
