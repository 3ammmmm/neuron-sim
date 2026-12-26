"""Fixed-mass adiabatic gas in closed cavities, as one more constraint of the PBD step just taken.

When the boundary work of one step would take more energy out of a cavity than its gas holds (a cavity
compressed hard in one step), that environment row is kept as it is for the step: position, velocity and
``gas_internal_energy`` unchanged. The other rows step as usual, and the row steps again once its work
fits. Both devices hold the same rows: the reference refuses such a batch, so the rows are then run one
by one, and a kernel result whose energy went negative is held.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, place, run_rows

# The refusal of the operator when the boundary work of a step exceeds the gas energy of a cavity.
_WORK = 'boundary work exceeds internal energy; reduce timestep'
# Constants without the environment axis; every other input has it first.
_SHARED = frozenset({'timestep', 'device', 'triangles', 'face_cavity', 'endpoints', 'iterations'})


def _call(**fields):
    result = ops.run('pbd_gas_cavity', **fields)
    return {'position': result.position, 'velocity': result.velocity, 'energy': result.next_internal_energy,
            'settled': result.cavity_valid}


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, internal_energy, device,
          **constants):
    """Run pbd_gas_cavity from the carried gas energy; returns position, velocity and the next energy.

    The operator runs on the environments the advance stepped; a row whose boundary work exceeds its gas
    energy keeps its state for the step (module docstring).
    """
    if not enabled.any():
        return {'position': position, 'velocity': velocity, 'internal_energy': internal_energy}
    step, start, carry, acceleration = continued(timestep, position, original_position)
    fields = dict(timestep=step, position=start, velocity=carry, acceleration=acceleration, inv_mass=inv_mass,
                  valid=valid, internal_energy=internal_energy, device=device, **constants)
    done, result = run_rows(_call, fields, _SHARED, np.flatnonzero(enabled), refusals=(_WORK,))
    if result is None:
        return {'position': position, 'velocity': velocity, 'internal_energy': internal_energy}
    fits = ~(np.asarray(result['settled'], bool) & (np.asarray(result['energy']) < 0)).any(axis=1)
    done = done[fits]
    return {'position': place(position, done, np.asarray(result['position'])[fits]),
            'velocity': place(velocity, done, np.asarray(result['velocity'])[fits]),
            'internal_energy': place(internal_energy, done, np.asarray(result['energy'])[fits])}
