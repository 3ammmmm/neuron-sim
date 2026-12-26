"""Heat exchange between attached cloth triangles and rigid bodies after each step of the cloth-rigid link.

An environment that holds a non-finite cloth position or temperature, or a non-finite body temperature, does not
exchange: the operator sees a finite stand-in for the row, and the cloth and body temperatures of the row stay as
they are. The other environments exchange as usual; when every environment is such a row the term does not run.
The step of the cloth-rigid link holds such a row too (``cloth_rigid_step``): on cpu and simulator the row keeps
its cloth and puts no load on its bodies.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def diverged(position, temperature, body_temperature):
    """(env,) bool: the rows with a non-finite node ``position`` (env, node, 3), node ``temperature`` (env, node) or
    ``body_temperature`` (env, body)."""
    return ~(np.isfinite(position).all(axis=(1, 2)) & np.isfinite(temperature).all(axis=1)
             & np.isfinite(body_temperature).all(axis=1))


def entry(position, temperature, body_temperature, opt, device, **constants):
    bad = diverged(position, temperature, body_temperature)
    if bad.all():
        return {'temperature_cloth': temperature, 'temperature_body': body_temperature}
    dt = position.dtype.type(opt.timestep)
    result = ops.run('cloth_rigid_heat', _joined.stand_in(position, bad), _joined.stand_in(temperature, bad),
                     body_temperature=_joined.stand_in(body_temperature, bad), dt=dt, device=device, **constants)
    return {'temperature_cloth': _joined.keep(np.asarray(result.temperature), temperature, bad),
            'temperature_body': _joined.keep(np.asarray(result.body_temperature), body_temperature, bad)}
