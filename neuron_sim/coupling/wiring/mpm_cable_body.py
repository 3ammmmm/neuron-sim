"""mpm_cable_body as the step of the mpm-cable-rigid link: the operator advances particles and a cable on bodies.

``Link("mpm", "cable", "rigid", mpm=..., cable=..., origin=..., spacing=..., grid_shape=..., edges=...,
rest_length=..., stiffness=..., damping=..., sample_edge=..., coordinate=..., axial_gain=..., transverse_gain=...,
body_id=..., anchor=..., axial_limit=inf, transverse_limit=inf, sample_valid=True)`` carries a particle set
(``position``, ``velocity``, ``mass``, ``valid``) on a quadratic grid of ``grid_shape`` nodes at ``origin``
and ``spacing``, and a cable (``position``, ``velocity``, ``inv_mass``, ``fixed``) whose nodes with a
``body_id`` other than -1 hang on model bodies at the body-local ``anchor``; the other arrays are the
operator's. Every step runs the operator once: force-free PIC of the particles with the cable drag, the cable
edges and the anchors, and the advection of the particles; nothing else acts on the particles or the cable.
The bodies are the model's (see ``_rigid``): the cable's loads on them reach the rigid step through
``qfrc_coupling``, and the operator's own body motion is not committed. The link state holds ``mpm_<field>``,
``cable_<field>``, ``cable_reaction`` and ``qfrc_coupling``. The step runs on the host (reference and simulator
devices).

An environment in which a valid particle or a cable node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch and puts no load on its bodies: the operator sees a finite stand-in
for it, the row keeps its particles, cable and reaction, its ``qfrc_coupling`` is zero,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. A row whose bodies are not finite
at the start of the step is kept the same way (``sim.read`` shows that row of the rigid state), and a row whose
step leaves a non-finite particle, cable node or body load puts no load on its bodies either. When every
environment is kept the step only clears ``qfrc_coupling``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined, _rigid

PARTICLES = ('position', 'velocity', 'mass', 'valid')
CABLE = ('position', 'velocity', 'inv_mass', 'fixed')
# the carried sets and their mask fields (_carried.nonfinite_rows): every cable node counts
SIDES = {'mpm': 'valid', 'cable': None}


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a cable node holds a NaN or an Inf in its
    position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, origin, spacing, grid_shape, parameters, device):
    body = _rigid.bodies(model, data)
    dt = data.dtype.type(model.opt.timestep)
    bad = diverged(data) | _carried.nonfinite(body.xpos, body.xquat, body.velocity, body.omega)
    if bad.all():
        return data.replace(qfrc_coupling=np.zeros_like(data.qfrc_coupling))

    def fed(value):
        return _joined.stand_in(value, bad)

    result = ops.run('mpm_cable_body', fed(data.mpm_position), fed(data.mpm_mass), fed(data.mpm_velocity),
                     fed(data.mpm_valid), origin, spacing, grid_shape, dt, cable_position=fed(data.cable_position),
                     cable_velocity=fed(data.cable_velocity), inv_mass=fed(data.cable_inv_mass),
                     fixed=fed(data.cable_fixed), xpos=fed(body.xpos), xquat=fed(body.xquat),
                     body_velocity=fed(body.velocity), omega=fed(body.omega), body_mass=body.mass,
                     inertia=body.inertia, body_fixed=body.fixed, device=device, **parameters)
    updates = {'mpm_position': result.particle_position, 'mpm_velocity': result.particle_velocity,
               'cable_position': result.cable.position, 'cable_velocity': result.cable.velocity,
               'cable_reaction': result.cable.reaction}
    updates = {name: np.asarray(value, data.dtype).reshape(getattr(data, name).shape)
               for name, value in updates.items()}
    shape = data.xipos.shape
    force = np.asarray(result.body_force, data.dtype).reshape(shape)
    torque = np.asarray(result.body_torque, data.dtype).reshape(shape)
    # no load from a kept row, nor from a row whose step left a non-finite particle, cable node or load
    quiet = bad | diverged({'mpm_valid': data.mpm_valid, **updates}) | _carried.nonfinite(force, torque)
    load = _rigid.commit(model, data, _joined.keep(force, 0, quiet) * dt, _joined.keep(torque, 0, quiet) * dt, dt)
    # a kept row keeps its particles, cable and reaction (every output is also read, so the batch holds them)
    updates = {name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()}
    return data.replace(**updates, qfrc_coupling=_joined.keep(load['qfrc_coupling'], 0, quiet))


def declare(sim, *, mpm, cable, origin, spacing, grid_shape, edges, rest_length, stiffness, damping, sample_edge,
            coordinate, axial_gain, transverse_gain, body_id, anchor, axial_limit=np.inf, transverse_limit=np.inf,
            sample_valid=True):
    """The step extension of the link and its initial arrays."""
    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the mpm-cable-rigid step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {**_carried.nodes('mpm-cable-rigid', 'mpm', mpm, nenv, dtype, PARTICLES),
               **_carried.nodes('mpm-cable-rigid', 'cable', cable, nenv, dtype, CABLE)}
    initial['cable_reaction'] = np.zeros_like(initial['cable_position'])
    spec, initial['qfrc_coupling'] = _rigid.state(nenv, sim._model.nv, dtype)
    parameters = dict(edges=np.asarray(edges), rest_length=rest_length, stiffness=stiffness, damping=damping,
                      sample_edge=np.asarray(sample_edge), coordinate=coordinate, axial_gain=axial_gain,
                      transverse_gain=transverse_gain, body_id=np.asarray(body_id), anchor=anchor,
                      axial_limit=axial_limit, transverse_limit=transverse_limit, sample_valid=sample_valid)
    outputs = ('mpm_position', 'mpm_velocity', 'cable_position', 'cable_velocity', 'cable_reaction')
    run = partial(_step, origin=tuple(map(float, np.broadcast_to(origin, (3,)))),
                  spacing=tuple(map(float, np.broadcast_to(spacing, (3,)))), grid_shape=tuple(map(int, grid_shape)),
                  parameters=parameters, device=sim._device)
    carried = {name: value for name, value in initial.items() if name != 'qfrc_coupling'}
    item = _carried.extension('mpm_cable_body', _rigid.PHASE, carried, outputs, run,
                              reads=(*_rigid.READS, 'cable_reaction'), writes=_rigid.WRITES, state=(spec,))
    return item, initial
