"""Sealed gas between a shell and a piston: settles the motion since the last step, loads the next one.

Before each step the gas is settled from the carried positions and stroke it was last settled at to
the current node positions and the stroke the user gives; the end-of-motion pressure loads become
the step's acceleration input (the carried base acceleration plus inverse mass times node force), so
loads never accumulate from step to step.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import merge


def _launch(device, fields):
    """The kernel of pbd_piston_chamber on the batch: it has no array-level device entry."""
    count, particles = fields['position'].shape[:2]
    energy = fields['internal_energy']
    kernel = ops.build('pbd_piston_chamber', (fields['triangles'], particles, energy.shape[1],
                                              fields['stroke'].shape[1]))
    ports = dict(position=fields['position'], next_position=fields['next_position'], inv_mass=fields['inv_mass'],
                 face_chamber=np.broadcast_to(fields['face_chamber'], (count, len(fields['face_chamber']))),
                 chamber_piston=np.broadcast_to(fields['chamber_piston'], (count, len(fields['chamber_piston']))),
                 piston_area=fields['piston_area'], stroke=fields['stroke'], next_stroke=fields['next_stroke'],
                 internal_energy=energy, external_pressure=fields['external_pressure'], node_valid=fields['valid'],
                 chamber_valid=fields['chamber_valid'])
    out = ops.launch(kernel, device=device, **ports)
    return out['node_force'], out['internal_energy'].reshape(energy.shape)


def entry(position, inv_mass, valid, enabled, acceleration, settled_position, stroke, next_stroke, internal_energy,
          base_acceleration, device, **constants):
    """Run pbd_piston_chamber on the motion since the last settlement.

    Returns the step's acceleration input, the new gas energy, and the positions and stroke the gas is
    now settled at. On the reference device this is the operator's reference; on a device it launches
    the operator's kernel.
    """
    if not enabled.any():
        return {'acceleration': acceleration, 'internal_energy': internal_energy,
                'settled_position': settled_position, 'stroke': stroke}
    fields = dict(position=settled_position, next_position=position, inv_mass=inv_mass, valid=valid,
                  stroke=stroke, next_stroke=next_stroke, internal_energy=internal_energy, **constants)
    if device == 'reference':
        result = ops.run('pbd_piston_chamber', device=device, **fields)
        force, energy = result.node_force, result.internal_energy
    else:
        force, energy = _launch(device, fields)
    load = base_acceleration + inv_mass[..., None] * np.asarray(force, base_acceleration.dtype)
    return {'acceleration': merge(enabled, acceleration, load),
            'internal_energy': merge(enabled, internal_energy, energy),
            'settled_position': merge(enabled, settled_position, position),
            'stroke': merge(enabled, stroke, next_stroke)}
