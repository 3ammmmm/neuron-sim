"""Plastic flow of distance rest lengths, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import merge

_EDGE_FIELDS = ('original_length', 'compression', 'stretch', 'flow_rate', 'min_ratio', 'max_ratio', 'compliance',
                'constraint_valid')


def _launch(device, step, start, predicted, inv_mass, valid, rest_length, endpoints, iterations, constants):
    """The kernel of pbd_distance_plastic on the batch: it has no array-level device entry.

    The kernel is built for the shared endpoints and launched port by port; the reset and
    tension-only masks are false, as the reference takes them when they are not given.
    """
    nenv, particles = inv_mass.shape
    edges = (nenv, len(endpoints))
    kernel = ops.build('pbd_distance_plastic', endpoints, particles, int(iterations))
    ports = dict(timestep=np.full((nenv, 3), step, np.float32), position=start, predicted_position=predicted,
                 inv_mass=inv_mass, valid=valid, rest_length=rest_length,
                 reset=np.zeros(edges, bool), tension_only=np.zeros(edges, bool),
                 **{name: np.broadcast_to(constants[name], edges) for name in _EDGE_FIELDS})
    names = kernel.reads if kernel.input_names is None else kernel.input_names
    out = ops.launch(kernel, device=device, **{name: ports[name] for name in names})
    moved, speed = (out[name].reshape(start.shape) for name in ('position', 'velocity'))
    plastic = out['rest_length'].reshape(rest_length.shape) if 'rest_length' in out else rest_length
    return moved, speed, plastic


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, rest_length, device,
          **constants):
    """Run pbd_distance_plastic from the start of the step to the advance's positions; returns the new rest lengths.

    On the reference device this is the operator's reference; on a device the operator's kernel is
    built for the endpoints and launched port by port.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'rest_length': rest_length}
    step = timestep.reshape(-1)[0]
    if device == 'reference':
        result = ops.run('pbd_distance_plastic', timestep=step, position=original_position,
                         predicted_position=position, inv_mass=inv_mass, valid=valid, rest_length=rest_length,
                         device=device, **constants)
        moved, speed, plastic = result.position, result.velocity, result.rest_length
    else:
        endpoints = np.asarray(constants['endpoints'])
        moved, speed, plastic = _launch(device, step, original_position, position, inv_mass, valid, rest_length,
                                        endpoints, constants['iterations'], constants)
    return {'position': merge(enabled, position, moved),
            'velocity': merge(enabled, velocity, speed),
            'rest_length': merge(enabled, rest_length, plastic)}
