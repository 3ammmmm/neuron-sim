"""Viscoelastic tetrahedral volume, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, merge, quarantine


def _launch(device, iterations, substeps, fields):
    """The kernel of pbd_volume_relaxation on the batch: it has no array-level device entry."""
    count, particles = fields['position'].shape[:2]
    kernel = ops.build('pbd_volume_relaxation', fields['endpoints'], particles, iterations, substeps)
    ports = {name: fields[name] for name in kernel.reads if name != 'timestep'}
    ports['timestep'] = np.full(count, fields['timestep'], np.float32)
    out = ops.launch(kernel, device=device, **ports)
    shape = fields['material_volume'].shape
    return out['position'], out['velocity'], out['material_volume'].reshape(shape)


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, material_volume, device, *,
          iterations, substeps, **constants):
    """Run pbd_volume_relaxation from the carried material volumes; returns position, velocity and volumes.

    The carried material volume is the history; a reset of the simulation restores its initial
    array, so the operator's own reset mask stays false. On the reference device this is the
    operator's reference; on a device it launches the operator's kernel.

    Only the environments the advance stepped change. An environment with a non-finite node position,
    velocity or inverse mass, or a non-finite carried material volume on an active cell, keeps its
    position, velocity and material volumes for the step; so does one whose new material volumes come
    out non-finite. One diverged environment therefore never writes NaN into the carried volumes or
    stops the others.
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'material_volume': material_volume}
    endpoints = np.asarray(constants['endpoints'])
    distinct = (np.diff(np.sort(endpoints, axis=1), axis=1) != 0).all(axis=1)
    active = np.broadcast_to(np.asarray(constants['constraint_valid'], bool), material_volume.shape)
    active = (active & np.asarray(valid, bool)[:, endpoints].all(axis=-1) & distinct
              & (np.asarray(constants['rest_volume']) != 0))
    keep = finite_rows(valid, position, original_position, velocity, inv_mass) & finite_rows(active, material_volume)
    stepped = np.asarray(enabled, bool) & keep
    if not stepped.any():
        return {'position': position, 'velocity': velocity, 'material_volume': material_volume}
    held, clean = quarantine(keep, valid, position=position, original_position=original_position,
                             velocity=velocity, inv_mass=inv_mass, material_volume=material_volume)
    step, start, carry, acceleration = continued(timestep, clean['position'], clean['original_position'])
    fields = dict(timestep=step, position=start, velocity=carry, acceleration=acceleration, inv_mass=clean['inv_mass'],
                  valid=held, material_volume=clean['material_volume'],
                  reset=np.zeros(material_volume.shape, bool), **constants)
    if device == 'reference':
        result = ops.run('pbd_volume_relaxation', iterations=iterations, substeps=substeps, device=device, **fields)
        moved, speed, volume = result.position, result.velocity, result.material_volume
    else:
        moved, speed, volume = _launch(device, iterations, substeps, fields)
    stepped &= finite_rows(active, np.asarray(volume))
    return {'position': merge(stepped, position, moved), 'velocity': merge(stepped, velocity, speed),
            'material_volume': merge(stepped, material_volume, volume)}
