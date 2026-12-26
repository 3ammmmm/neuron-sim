"""Gas chambers in closed shells exchanging gas through valves, as one more constraint of the PBD step.

The operator refuses a shell that is collapsed, inverted, has a zero-area face or is not finite, at the
start or at the end of the step. Here such an environment row is kept as it is for the step (position,
velocity and ``chamber_inventory`` unchanged: no exchange and no pressure load), and so is a row with a
non-finite node position, velocity or inverse mass. The other rows step as usual. Errors in the static
topology (faces, chamber labels, valves) are still refused for the whole batch.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, place, run_rows

# The refusal of the operator when a shell is degenerate at the start or the end of the step.
_SHELL = 'expected nondegenerate outward shells with positive signed volume'
# Inputs without the environment axis; every other input has it first.
_SHARED = frozenset({'timestep', 'device', 'triangles', 'face_chamber', 'valves', 'one_way'})


def _degenerate(position, triangles, face_chamber, chambers):
    """``(nenv,)`` bool: rows whose shells the operator would refuse at ``position``.

    The test is the operator's own: a chamber volume that is not finite and positive, or a face with a
    zero normal. Returns None when the topology is not usable, so that the operator refuses it with its
    own message.
    """
    triangles, face_chamber = np.asarray(triangles), np.asarray(face_chamber)
    nnode = position.shape[1]
    if (triangles.ndim != 2 or triangles.shape[1:] != (3,) or triangles.dtype.kind not in 'iu'
            or face_chamber.shape != (len(triangles),) or face_chamber.dtype.kind not in 'iu'
            or np.any((triangles < 0) | (triangles >= nnode)) or np.any((face_chamber < 0) | (face_chamber >= chambers))
            or len(np.unique(face_chamber)) != chambers):
        return None
    anchors = triangles[np.unique(face_chamber, return_index=True)[1], 0]
    first, second, third = (position[:, column] for column in triangles.T)
    with np.errstate(all='ignore'):
        normal = np.cross(second - first, third - first)
        moment = np.sum((first - position[:, anchors[face_chamber]]) * normal, axis=-1)
        volume = np.zeros((len(position), chambers), position.dtype)
        np.add.at(volume, (slice(None), face_chamber), moment)
        volume /= 6
    return ~(np.isfinite(volume) & (volume > 0)).all(axis=1) | np.all(normal == 0, axis=-1).any(axis=1)


def _launch(device, fields):
    """The kernel of pbd_chamber_valves on the batch: it has no array-level device entry."""
    count, particles = fields['position'].shape[:2]
    valves = fields['valves']
    kernel = ops.build('pbd_chamber_valves', (fields['triangles'], fields['face_chamber'], particles, valves))
    candidates = dict(timestep=np.full((count, 3), fields['timestep'], np.float32),
                      original_position=fields['position'], initial_velocity=fields['velocity'],
                      acceleration=fields['acceleration'], inv_mass=fields['inv_mass'], valid=fields['valid'],
                      initial_inventory=fields['inventory'], external_pressure=fields['external_pressure'],
                      conductance=fields['conductance'], opening=fields['opening'],
                      one_way=np.broadcast_to(fields['one_way'], (count, len(valves))))
    names = kernel.reads if kernel.input_names is None else kernel.input_names
    out = ops.launch(kernel, device=device, **{name: candidates[name] for name in names})
    return out['position'], out['velocity'], out['inventory'].reshape(fields['inventory'].shape)


def _call(device, **fields):
    if device == 'reference':
        result = ops.run('pbd_chamber_valves', device=device, **fields)
        return {'position': result.position, 'velocity': result.velocity, 'inventory': result.inventory}
    moved, speed, gas = _launch(device, fields)
    return {'position': moved, 'velocity': speed, 'inventory': gas}


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, inventory, opening, device,
          **constants):
    """Run pbd_chamber_valves from the carried gas inventory; returns position, velocity and inventory.

    The operator's explicit step measures the chambers at the start of the step, exchanges gas
    through the valves and adds the pressure loads to the continued motion. On the reference
    device this is the operator's reference; on a device it launches the operator's kernel. It runs
    on the environments the advance stepped; a row with a degenerate shell or non-finite nodes keeps
    its state for the step (module docstring).
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'inventory': inventory}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    fields = dict(timestep=step, position=start, velocity=carry, acceleration=acceleration, inv_mass=inv_mass,
                  valid=valid, inventory=inventory, opening=opening, device=device, **constants)
    chambers = np.shape(inventory)[1] if np.ndim(inventory) == 2 else -1
    rows = enabled & finite_rows(valid, position, original_position, velocity, inv_mass)
    before = _degenerate(start, constants.get('triangles'), constants.get('face_chamber'), chambers)
    if before is not None:
        rows &= ~before
    done, result = run_rows(_call, fields, _SHARED, np.flatnonzero(rows), refusals=(_SHELL,))
    if result is None:
        return {'position': position, 'velocity': velocity, 'inventory': inventory}
    moved = np.asarray(result['position'])
    after = _degenerate(moved, constants['triangles'], constants['face_chamber'], chambers)
    fits = np.ones(len(done), bool) if after is None else ~after
    done = done[fits]
    return {'position': place(position, done, moved[fits]),
            'velocity': place(velocity, done, np.asarray(result['velocity'])[fits]),
            'inventory': place(inventory, done, np.asarray(result['inventory'])[fits])}
