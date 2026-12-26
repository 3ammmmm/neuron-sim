"""Regional surface growth, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, merge


def _launch(device, iterations, **fields):
    """The kernel of pbd_surface_growth on the batch: it has no array-level device entry."""
    module = ops.locate('pbd_surface_growth', 'kernel')
    position, effective_time = fields['position'], fields['effective_time']
    count, particles = position.shape[:2]
    model = module.GrowthModel(particles, fields['triangles'], effective_time.shape[1], iterations)
    kernel = ops.build('pbd_surface_growth', model)
    ports = {name: fields[name] for name in kernel.reads if name not in ('timestep', 'region')}
    ports['timestep'] = np.full((count, 3), fields['timestep'], np.float32)
    ports['region'] = np.broadcast_to(fields['region'], (count, len(fields['region'])))
    out = ops.launch(kernel, device=device, **ports)
    return out['material'].reshape(fields['material'].shape), out['position'], out['velocity']


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, material, effective_time,
          device, *, iterations, **constants):
    """Run pbd_surface_growth from the carried UV charts; returns position, velocity and the grown charts.

    On the reference device this is the operator's reference; on a device it launches the
    operator's kernel, which takes the same inputs per environment.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'material': material}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    fields = dict(timestep=step, position=start, velocity=carry, acceleration=acceleration, inv_mass=inv_mass,
                  valid=valid, material=material, effective_time=effective_time, **constants)
    if device == 'reference':
        result = ops.run('pbd_surface_growth', iterations=iterations, device=device, **fields)
        chart, moved, speed = result.material, result.position, result.velocity
    else:
        chart, moved, speed = _launch(device, iterations, **fields)
    return {'position': merge(enabled, position, moved), 'velocity': merge(enabled, velocity, speed),
            'material': merge(enabled, material, chart)}
