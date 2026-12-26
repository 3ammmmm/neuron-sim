"""Distance, signed tetrahedron volume and cosine bending sweeps as the mixed-mode PBD advance."""

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.adapters import port_names
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.wiring.common import mixed_ports, nodes, on_device, stepped

VOLUME = ('rest_volume', 'strength', 'volume_valid')


def _launch(device, arguments):
    """The kernel of pbd_mixed_step on the batch: it has no array-level device entry."""
    count, particles = arguments['valid'].shape
    topology = tuple(arguments[name + '_endpoints'] for name in ('distance', 'volume', 'angle'))
    kernel = ops.build('pbd_mixed_step', (particles, *topology, arguments['iterations']))
    names = port_names(kernel)[0]
    ports = {}
    for name in names:
        if name == 'timestep':
            ports[name] = np.full((count, 3), arguments['timestep'], np.float32)
        elif name.endswith('valid'):
            ports[name] = arguments[name].astype(np.int32)
        else:
            ports[name] = arguments[name].astype(np.float32)
    out = ops.launch(kernel, device=device, **ports)
    return out['predicted_position'], out['position'], out['velocity']


def _check_volume(arguments):
    """Refuse what the reference refuses before the kernel runs: a non-finite rest_volume or strength on
    an active cell would send NaN into every corner, and the commit would name a fixed node instead."""
    endpoints = arguments['volume_endpoints']
    if endpoints.ndim != 2 or endpoints.shape[1] != 4 or not len(endpoints):
        return
    valid = np.asarray(arguments['valid'], bool)
    cells = np.asarray(arguments['volume_valid'], bool) & valid[:, endpoints].all(axis=-1)
    if not (np.all(np.isfinite(arguments['rest_volume'][cells])) and np.all(np.isfinite(arguments['strength'][cells]))):
        raise ValueError('active volume cells require finite rest_volume and strength')


def advance(state, rows, inputs, carried, device):
    """Run pbd_mixed_step on the bound step state; returns the committed state.

    The plan's distance and angle rows are its distance and bending families. ``inputs`` holds
    ``iterations`` and the volume family: ``volume_endpoints`` (V, 4) and ``rest_volume``,
    ``strength``, ``volume_valid`` (nenv, V). The operator keeps no multipliers: the step's stay zero.
    """
    plan, data = state.plan, state.data
    dtype = data['position'].dtype
    volume = {name: np.asarray(inputs[name], bool if name == 'volume_valid' else dtype)[rows] for name in VOLUME}
    arguments = dict(**nodes(state, device), distance_endpoints=plan.endpoints('distance'),
                     rest_length=on_device(device, data['distance_rest']), distance_valid=data['distance_valid'],
                     volume_endpoints=np.asarray(inputs['volume_endpoints']),
                     **{name: on_device(device, value) for name, value in volume.items()},
                     angle_endpoints=plan.endpoints('angle'), rest_cosine=on_device(device, data['angle_rest']),
                     angle_valid=data['angle_valid'], iterations=inputs['iterations'])
    if device == 'reference':
        result = ops.run('pbd_mixed_step', device=device, **arguments)
        predicted, position, velocity = result.predicted_position, result.position, result.velocity
    else:
        _check_volume(arguments)
        predicted, position, velocity = _launch(device, arguments)
    output = ports.commit(state, stepped(state, predicted_position=predicted, position=position, velocity=velocity,
                                         **mixed_ports(state)))
    return output, {}
