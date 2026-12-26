"""sph_fem_body as the step of the sph-fem-rigid link: the operator advances particles and solid nodes on bodies.

``Link("sph", "fem", "rigid", sph=..., fem=..., reference=..., tets=..., faces=..., weights=..., boundary_mass=...,
smoothing_length=..., reference_density=..., pressure_coefficient=..., viscosity=..., points=..., candidates=...,
body_id=..., local_anchor=..., stiffness=..., damping=..., active=True, external_force=0, node_force=0,
element_force=None, element_valid=True)`` carries a particle set (``position``, ``velocity``, ``mass``,
``valid``) and the solid nodes (``position``, ``velocity``, ``inv_mass``, ``fixed``) of the mesh ``reference``
and ``tets``; the reference ``points`` (link, 3) embedded in their ``candidates`` tetrahedra are tied by springs
and dashpots to model body ``body_id`` (link,) at the COM-local ``local_anchor``; the other arrays are the
operator's, its optional loads held for every step. Every step runs the operator once: the step of
sph_fem_coupling with the link loads added to the solid nodes; nothing else acts on the particles or the nodes.
The bodies are the model's (see ``_rigid``): the link loads on them reach the rigid step through
``qfrc_coupling``, and the operator's own body motion is not committed. The link state holds ``sph_<field>``,
``fem_<field>`` and ``qfrc_coupling``. The step runs on the host (reference and simulator devices).

An environment in which a valid particle or a solid node holds a NaN or an Inf in its position or velocity
(:func:`diverged`, that of sph_fem_coupling) does not stop the batch and puts no load on its bodies: the
operator sees a finite stand-in for it, the row keeps its particles and nodes, its ``qfrc_coupling`` is zero,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. A row whose bodies are not finite
at the start of the step is kept the same way (``sim.read`` shows that row of the rigid state), and a row whose
step leaves a non-finite particle, solid node or body load puts no load on its bodies either. When every
environment is kept the step only clears ``qfrc_coupling``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined, _rigid
from neuron_sim.coupling.wiring.sph_fem_coupling import OUTPUTS, diverged, nodes, outputs


def _step(model, data, *, parameters, built, device):
    body = _rigid.bodies(model, data)
    dt = data.dtype.type(model.opt.timestep)
    bad = diverged(data) | _carried.nonfinite(body.xpos, body.xquat, body.velocity, body.omega)
    if bad.all():
        return data.replace(qfrc_coupling=np.zeros_like(data.qfrc_coupling))

    def fed(value):
        return _joined.stand_in(value, bad)

    scene = dict(pos=fed(data.sph_position), vel=fed(data.sph_velocity), mass=fed(data.sph_mass),
                 valid=fed(data.sph_valid), position=fed(data.fem_position), velocity=fed(data.fem_velocity),
                 inv_mass=fed(data.fem_inv_mass), fixed=fed(data.fem_fixed), dt=dt, xpos=fed(body.xpos),
                 xquat=fed(body.xquat), body_velocity=fed(body.velocity), omega=fed(body.omega), body_mass=body.mass,
                 inertia=body.inertia, body_fixed=body.fixed, **parameters)
    if device == 'reference':
        result = ops.run('sph_fem_body', device=device, **scene)
    else:
        if 'kernel' not in built:
            built['kernel'] = ops.build('sph_fem_body', scene)
        result = ops.run('sph_fem_body', built['kernel'], scene, device=device)
    updates = outputs(data, result, False)
    shape = data.xipos.shape
    force = np.asarray(_joined.output(result, 'body_force'), data.dtype).reshape(shape)
    torque = np.asarray(_joined.output(result, 'body_torque'), data.dtype).reshape(shape)
    # no load from a kept row, nor from a row whose step left a non-finite particle, solid node or load
    quiet = bad | diverged({'sph_valid': data.sph_valid, **updates}) | _carried.nonfinite(force, torque)
    load = _rigid.commit(model, data, _joined.keep(force, 0, quiet) * dt, _joined.keep(torque, 0, quiet) * dt, dt)
    # a kept row keeps its particles and nodes (they are read, so the batch holds them)
    updates = {name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()}
    return data.replace(**updates, qfrc_coupling=_joined.keep(load['qfrc_coupling'], 0, quiet))


def declare(sim, *, sph, fem, reference, tets, faces, weights, boundary_mass, smoothing_length, reference_density,
            pressure_coefficient, viscosity, points, candidates, body_id, local_anchor, stiffness, damping,
            active=True, external_force=0, node_force=0, element_force=None, element_valid=True):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-fem-rigid step runs on the host; device "trainium" '
                                  'has '
                                  'no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = nodes('sph-fem-rigid', sph, fem, nenv, dtype)
    spec, initial['qfrc_coupling'] = _rigid.state(nenv, sim._model.nv, dtype)
    body_id = np.asarray(body_id)
    if body_id.ndim != 1 or body_id.dtype.kind not in 'iu' or np.any((body_id < 0) | (body_id >= sim._model.nbody)):
        raise OptionsError('coupling Options.links: sph-fem-rigid body_id must be (link,) model body slots')
    parameters = dict(reference=np.asarray(reference, dtype), tets=np.asarray(tets), faces=np.asarray(faces),
                      weights=np.asarray(weights, dtype), boundary_mass=boundary_mass,
                      smoothing_length=smoothing_length, reference_density=reference_density,
                      pressure_coefficient=pressure_coefficient, viscosity=viscosity,
                      points=np.asarray(points, dtype), candidates=np.asarray(candidates), body_id=body_id,
                      local_anchor=np.asarray(local_anchor, dtype), stiffness=stiffness, damping=damping,
                      active=active, external_force=external_force, node_force=node_force,
                      element_force=element_force, element_valid=element_valid)
    run = partial(_step, parameters=parameters, built={}, device=sim._device)
    carried = {name: value for name, value in initial.items() if name != 'qfrc_coupling'}
    item = _carried.extension('sph_fem_body', _rigid.PHASE, carried, OUTPUTS, run, reads=_rigid.READS,
                              writes=_rigid.WRITES, state=(spec,))
    return item, initial
