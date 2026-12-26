"""Force-stage member ``friction_brake_drive``: friction brakes sharing a stopping impulse per shaft.

Constant ``shaft_id`` (nu,) maps each brake actuator to a shaft (-1: not a brake; such actuators keep
their force). The shafts are ``0 .. max(shaft_id)``, each with at least one brake; a shaft's speed is the
actuator velocity of its first brake in the step. The brake request is the law force, clipped at zero (a
negative command releases the brake). Requests capped by ``max_torque``, faded from ``onset`` to
``cutoff`` by the brake temperature, share a stopping impulse no larger than stops ``inertia`` (per shaft)
within the timestep; the brake force becomes the average torque of that impulse, opposing the shaft
speed. The step itself integrates the joint velocities with it. State
``friction_brake_drive_temperature`` (brakes, raw degrees Celsius: give the starting temperature, normally
``ambient``, with ``Options(initial=...)``) and ``_dissipated_energy`` are fed back on the next step;
``_heat`` reports the step. Optional ``enabled`` is a scalar or one flag per brake.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.wiring.motor_current import timestep

STAGE = 'force'
READS = ()
CONSTANTS = ('shaft_id', 'inertia', 'max_torque', 'ambient', 'capacity', 'conductance', 'onset', 'cutoff')
OPTIONAL = ('enabled',)


def _brakes(shaft_id):
    return np.flatnonzero(np.asarray(shaft_id) >= 0)


def state(constants):
    brakes = len(_brakes(constants['shaft_id']))
    return (('temperature', (brakes,), 'real'), ('dissipated_energy', (brakes,), 'real'),
            ('heat', (brakes,), 'real'))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    shaft = np.asarray(constants['shaft_id'])
    brakes = shaft[shaft >= 0]
    if (shaft.shape != (model.nu,) or shaft.dtype.kind not in 'iu' or np.any(shaft < -1) or not brakes.size
            or not np.array_equal(np.unique(brakes), np.arange(brakes.max() + 1))):
        raise OptionsError('actuation Options.inserts: friction_brake_drive needs shaft_id as nu shaft indices or -1, '
                           'every shaft 0 .. max with a brake')


def apply(m, d, ctrl, force, state, *, shaft_id, inertia, max_torque, ambient, capacity, conductance, onset,
          cutoff, enabled=True):
    candidate = force['actuator_force']
    shaft_id = np.asarray(shaft_id)
    brakes = _brakes(shaft_id)
    shaft = shaft_id[brakes]
    first = np.unique(shaft, return_index=True)[1]
    velocity = d.actuator_velocity[:, brakes][:, first]
    request = np.maximum(candidate[:, brakes], 0)
    result = ops.reference('friction_brake_drive')(
        d.actuator_moment[:, brakes], shaft, velocity, inertia, request, max_torque, state['temperature'],
        timestep(m, candidate.dtype), ambient, capacity, conductance, onset, cutoff,
        dissipated_energy=state['dissipated_energy'], enabled=np.asarray(enabled, dtype=bool))
    after = candidate.copy()
    after[:, brakes] = result.actuator_force
    return ({'actuator_force': after},
            {'temperature': result.temperature, 'dissipated_energy': result.dissipated_energy, 'heat': result.heat})
