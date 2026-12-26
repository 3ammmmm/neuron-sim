"""Ties fine nodes to interpolated coarse edges and faces as one more constraint of the PBD step just taken.

On the simulator and the device the kernel has no array-level entry: it is built for the node count,
the binding table and the sweep count, and launched port by port.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def run(timestep, position, original_position, velocity, inv_mass, valid, enabled, device, rest_position, weights,
        bindings, constraint_valid, iterations):
    """Run ``pbd_hanging_nodes`` from the start of the step toward the advance's projected positions.

    Its prediction lands on those positions, its projection continues from them and its velocity
    recovery measures from the start of the step, as if it were projected after the advance's rounds.
    With ``Plan(mode='compliant', substeps > 1)`` it follows the last substep and its velocity is recovered
    over the whole step. Returns ``position`` and ``velocity``, changed only for the environments the
    advance stepped.
    Constants, as ``pbd_hanging_nodes`` takes them: ``bindings`` ``(C, 3)`` or ``(C, 4)`` node indices,
    the fine node then an edge or a triangle (an edge in a four-wide table ends in -1); ``weights``
    ``(nenv, C, K - 1)`` interpolation weights; ``rest_position`` ``(nenv, nnode, 3)``, the positions the
    displacements are measured from; ``constraint_valid`` ``(nenv, C)``; ``iterations`` sweeps.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity}
    real = position.dtype
    step, start, carry, acceleration = continued(timestep, position, original_position)
    rest_position, weights = np.asarray(rest_position, real), np.asarray(weights, real)
    bindings, constraint_valid = np.asarray(bindings), np.asarray(constraint_valid, bool)
    if device == 'reference':
        result = ops.run('pbd_hanging_nodes', timestep=step, position=start, velocity=carry,
                         acceleration=acceleration, inv_mass=inv_mass, rest_position=rest_position, weights=weights,
                         bindings=bindings, valid=valid, constraint_valid=constraint_valid, iterations=iterations,
                         device=device)
        moved, sped = result.position, result.velocity
    else:
        nenv, count = len(position), position.shape[1]
        kernel = ops.build('pbd_hanging_nodes', count, *bindings.shape, iterations)
        ports = dict(timestep=np.full((nenv, 3), step, real), position=start, velocity=carry,
                     acceleration=acceleration, inv_mass=inv_mass, valid=valid, rest_position=rest_position,
                     weights=weights, bindings=np.broadcast_to(bindings, (nenv, *bindings.shape)),
                     constraint_valid=constraint_valid)
        names = kernel.reads if kernel.input_names is None else kernel.input_names
        tiles = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
        moved, sped = (tiles[name].reshape(position.shape) for name in ('projected_position', 'recovered_velocity'))
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, sped)}
