"""sph_fem_coupling as the step of the sph-fem link: the operator advances particles and tetrahedral nodes.

``Link("sph", "fem", sph=..., fem=..., reference=..., tets=..., faces=..., weights=..., boundary_mass=...,
smoothing_length=..., reference_density=..., pressure_coefficient=..., viscosity=..., external_force=0,
node_force=0, element_force=None, element_valid=True)`` carries a particle set (``position``, ``velocity``,
``mass``, ``valid``) and the solid nodes (``position``, ``velocity``, ``inv_mass``, ``fixed``) of the mesh
``reference`` (V, 3) and ``tets`` (T, 4); the other arrays are the operator's, its optional loads held for every
step. Every step runs the operator once: the SPH fluid step with the boundary samples on the mesh surface and the
nodal step of the solid under the fluid feedback and the given loads; nothing else acts on the particles or the
nodes (the solid's element forces are the given ``element_force``). The link state holds ``sph_<field>`` and
``fem_<field>``. The step runs on the host (reference and simulator devices).

``Options(Link("sph", "fem", ...), variant="sph_fem_wall")`` runs sph_fem_wall as the step instead (module
``sph_fem_wall``).

An environment in which a valid particle or a solid node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch: the operator sees a finite stand-in for it, the row keeps its
particles and nodes, ``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. When every
environment diverged the step does not run. The sph_fem_wall variant follows the same rule.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined

PARTICLES = ('position', 'velocity', 'mass', 'valid')
SOLID = ('position', 'velocity', 'inv_mass', 'fixed')
OUTPUTS = ('sph_position', 'sph_velocity', 'fem_position', 'fem_velocity')
# the carried sets and their mask fields (_carried.nonfinite_rows): every solid node counts
SIDES = {'sph': 'valid', 'fem': None}
CARRIED = tuple(f'sph_{name}' for name in PARTICLES) + tuple(f'fem_{name}' for name in SOLID)


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a solid node holds a NaN or an Inf in its
    position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def fed(data, bad):
    """The carried particle and node fields of the batch ``data`` by name, with a finite stand-in for the rows
    ``bad`` (``_joined.stand_in``)."""
    return {name: _joined.stand_in(getattr(data, name), bad) for name in CARRIED}


def nodes(link, sph, fem, nenv, dtype):
    """The initial arrays of the particle set and the solid nodes the link carries."""
    return {**_carried.nodes(link, 'sph', sph, nenv, dtype, PARTICLES),
            **_carried.nodes(link, 'fem', fem, nenv, dtype, SOLID)}


def outputs(data, result, bad):
    """The carried positions and velocities from an operator result with ``pos``, ``vel``, ``position`` and
    ``velocity``, by name; the rows ``bad`` keep their values in ``data``."""
    keys = dict(zip(OUTPUTS, ('pos', 'vel', 'position', 'velocity'), strict=True))
    return {name: _joined.keep(np.asarray(_joined.output(result, key), data.dtype).reshape(getattr(data, name).shape),
                               getattr(data, name), bad)
            for name, key in keys.items()}


def commit(data, result, bad=False):
    """``data`` with the carried positions and velocities of an operator result (:func:`outputs`); the rows
    ``bad`` keep theirs."""
    return data.replace(**outputs(data, result, bad))


def _step(model, data, *, parameters, device):
    bad = diverged(data)
    if bad.all():
        return data
    fields = fed(data, bad)
    result = ops.run('sph_fem_coupling', fields['sph_position'], fields['sph_velocity'], fields['sph_mass'],
                     fields['sph_valid'], parameters['reference'], parameters['tets'], fields['fem_position'],
                     fields['fem_velocity'], fields['fem_inv_mass'], fields['fem_fixed'], parameters['faces'],
                     parameters['weights'], parameters['boundary_mass'], parameters['smoothing_length'],
                     parameters['reference_density'], parameters['pressure_coefficient'], parameters['viscosity'],
                     data.dtype.type(model.opt.timestep), device=device, **parameters['loads'])
    # a diverged row keeps its particles and nodes (they are read, so the batch holds them)
    return commit(data, result, bad)


def declare(sim, *, sph, fem, reference, tets, faces, weights, boundary_mass, smoothing_length, reference_density,
            pressure_coefficient, viscosity, external_force=0, node_force=0, element_force=None, element_valid=True):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-fem step runs on the host; device "trainium" has no '
                                  'program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = nodes('sph-fem', sph, fem, nenv, dtype)
    reference, tets = np.asarray(reference, dtype), np.asarray(tets)
    if reference.shape != (initial['fem_position'].shape[1], 3) or tets.ndim != 2 or tets.shape[1] != 4:
        raise OptionsError('coupling Options.links: sph-fem reference must be (node, 3) for the fem nodes and tets '
                           '(T, 4)')
    parameters = dict(reference=reference, tets=tets, faces=np.asarray(faces), weights=np.asarray(weights, dtype),
                      boundary_mass=boundary_mass, smoothing_length=smoothing_length,
                      reference_density=reference_density, pressure_coefficient=pressure_coefficient,
                      viscosity=viscosity, loads=dict(external_force=external_force, node_force=node_force,
                                                      element_force=element_force, element_valid=element_valid))
    run = partial(_step, parameters=parameters, device=sim._device)
    return _carried.extension('sph_fem_coupling', 'advance', initial, OUTPUTS, run), initial
