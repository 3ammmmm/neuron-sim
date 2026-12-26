"""sph_fem_wall as the step of the sph-fem link: the operator advances particles and the wall nodes.

``Options(Link("sph", "fem", sph=..., fem=..., faces=..., weights=..., surface_density=..., smoothing_length=...,
reference_density=..., pressure_coefficient=..., viscosity=..., origin=(0, 0, 0)), variant="sph_fem_wall")``
carries a particle set (``position``, ``velocity``, ``mass``, ``valid``) and the solid nodes (``position``,
``velocity``, ``inv_mass``, ``fixed``; free nodes need a positive inverse mass); ``faces`` (sample, 3) name solid
nodes of each wall sample in the order of its ``weights``, and the other arrays are the operator's. Every step
runs the operator once, in place of sph_fem_coupling: the pressure and viscous wall loads at the samples, the
particle step under them and the nodal step of the solid under their reaction; nothing else acts on the
particles or the nodes. The link state holds ``sph_<field>`` and ``fem_<field>``. The step runs on the host
(reference and simulator devices).

An environment in which a valid particle or a solid node holds a NaN or an Inf in its position or velocity
(:func:`diverged`, that of sph_fem_coupling) does not stop the batch: the operator sees a finite stand-in for it,
the row keeps its particles and nodes, ``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers
it. When every environment diverged the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried
from neuron_sim.coupling.wiring.sph_fem_coupling import OUTPUTS, commit, diverged, fed, nodes


def _step(model, data, *, parameters, device):
    bad = diverged(data)
    if bad.all():
        return data
    fields = fed(data, bad)
    result = ops.run('sph_fem_wall', fields['sph_position'], fields['sph_velocity'], fields['sph_mass'],
                     fields['sph_valid'], fields['fem_position'], fields['fem_velocity'], fields['fem_inv_mass'],
                     fields['fem_fixed'], dt=data.dtype.type(model.opt.timestep), device=device, **parameters)
    # a diverged row keeps its particles and nodes (they are read, so the batch holds them)
    return commit(data, result, bad)


def declare(sim, *, sph, fem, faces, weights, surface_density, smoothing_length, reference_density,
            pressure_coefficient, viscosity, origin=(0, 0, 0)):
    """The step extension of the link and its initial arrays."""
    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph_fem_wall step runs on the host; device "trainium" '
                                  'has '
                                  'no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = nodes('sph-fem', sph, fem, nenv, dtype)
    parameters = dict(faces=np.asarray(faces), weights=np.asarray(weights, dtype), surface_density=surface_density,
                      smoothing_length=smoothing_length, reference_density=reference_density,
                      pressure_coefficient=pressure_coefficient, viscosity=viscosity,
                      origin=np.asarray(origin, dtype))
    run = partial(_step, parameters=parameters, device=sim._device)
    return _carried.extension('sph_fem_wall', 'advance', initial, OUTPUTS, run), initial
