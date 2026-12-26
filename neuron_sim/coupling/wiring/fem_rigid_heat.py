"""Heat exchange between FEM boundary faces and rigid bodies after each step of the fem-rigid link.

The FEM temperature is the link's own ``temperature`` field; the mesh comes from the link declaration.

An environment that holds a non-finite FEM position or temperature, or a non-finite body temperature, does not
exchange: the operator sees a finite stand-in for the row, and the FEM and body temperatures of the row stay as
they are. The other environments exchange as usual; when every environment is such a row the term does not run.
The step of the fem-rigid link holds such a row too (``fem_rigid_step``): on cpu and simulator the row keeps
its FEM nodes and puts no load on its bodies.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.coupling.wiring.cloth_rigid_heat import diverged


def entry(current, temperature, body_temperature, sim, device, **constants):
    from neuron_sim.coupling.fem_rigid import fem_rigid_step

    bad = diverged(current, temperature, body_temperature)
    if bad.all():
        return {'temperature': temperature, 'temperature_body': body_temperature}
    mesh = sim._model.stat[fem_rigid_step.__name__ + '.mesh']
    dt = current.dtype.type(sim._model.opt.timestep)
    result = ops.run('fem_rigid_heat', mesh.reference, mesh.tets, _joined.stand_in(current, bad),
                     _joined.stand_in(temperature, bad), body_temperature=_joined.stand_in(body_temperature, bad),
                     dt=dt, device=device, **constants)
    return {'temperature': _joined.keep(np.asarray(result.temperature), temperature, bad),
            'temperature_body': _joined.keep(np.asarray(result.body_temperature), body_temperature, bad)}
