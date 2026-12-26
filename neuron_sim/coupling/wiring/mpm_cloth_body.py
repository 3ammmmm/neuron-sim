"""mpm_cloth_body as the step of the mpm-cloth-rigid link: the operator advances particles and cloth on bodies.

``Link("mpm", "cloth", "rigid", mpm=..., cloth=..., origin=..., spacing=..., grid_shape=..., face=...,
sample_face=..., barycentric=..., friction=..., bindings=..., weights=..., local_offset=..., stiffness=...,
damping=..., normal_limit=inf, active=True)`` carries a particle set (``position``, ``velocity``, ``mass``,
``valid``) on a quadratic grid of ``grid_shape`` nodes at ``origin`` and ``spacing``, and cloth nodes
(``position``, ``velocity``, ``mass``, ``fixed``) whose ``bindings`` rows (node0, node1, node2, body) attach
them to model bodies; the other arrays are the operator's. Every step runs the operator once: the PIC exchange
of the particles with the cloth samples, the attachments, the cloth node update and the advection of the
particles; nothing else acts on the particles or the cloth. The bodies are the model's (see ``_rigid``): the
attachment impulses on them reach the rigid step through ``qfrc_coupling``, and the operator's own body motion
is not committed. The link state holds ``mpm_<field>``, ``cloth_<field>``, ``cloth_reaction`` and
``qfrc_coupling``. The step runs on the host (reference and simulator devices).

An environment in which a valid particle or a cloth node holds a NaN or an Inf in its position or velocity
(:func:`diverged`) does not stop the batch and puts no load on its bodies: the operator sees a finite stand-in
for it, the row keeps its particles, cloth and reaction, its ``qfrc_coupling`` is zero,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. A row whose bodies are not finite
at the start of the step is kept the same way (``sim.read`` shows that row of the rigid state), and a row whose
step leaves a non-finite particle, cloth node or body impulse puts no load on its bodies either. When every
environment is kept the step only clears ``qfrc_coupling``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined, _rigid

PARTICLES = ('position', 'velocity', 'mass', 'valid')
CLOTH = ('position', 'velocity', 'mass', 'fixed')
# the carried sets and their mask fields (_carried.nonfinite_rows): every cloth node counts
SIDES = {'mpm': 'valid', 'cloth': None}


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a cloth node holds a NaN or an Inf in its
    position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, origin, spacing, grid_shape, parameters, options, device):
    body = _rigid.bodies(model, data)
    dt = data.dtype.type(model.opt.timestep)
    bad = diverged(data) | _carried.nonfinite(body.xpos, body.xquat, body.velocity, body.omega)
    if bad.all():
        return data.replace(qfrc_coupling=np.zeros_like(data.qfrc_coupling))

    def fed(value):
        return _joined.stand_in(value, bad)

    result = ops.run('mpm_cloth_body', fed(data.mpm_position), fed(data.mpm_mass), fed(data.mpm_velocity),
                     fed(data.mpm_valid), origin, spacing, grid_shape, fed(data.cloth_position),
                     fed(data.cloth_velocity), fed(data.cloth_mass), parameters['face'], parameters['sample_face'],
                     parameters['barycentric'], parameters['friction'], fed(body.xpos), fed(body.xquat),
                     fed(body.velocity), fed(body.omega), body.mass, body.inertia, parameters['bindings'],
                     parameters['weights'], parameters['local_offset'], parameters['stiffness'],
                     parameters['damping'], dt, fixed=fed(data.cloth_fixed), body_fixed=body.fixed, device=device,
                     **options)
    updates = {'mpm_position': result.particle_position, 'mpm_velocity': result.particle_velocity,
               'cloth_position': result.cloth.position, 'cloth_velocity': result.cloth.velocity,
               'cloth_reaction': result.cloth.reaction}
    updates = {name: np.asarray(value, data.dtype).reshape(getattr(data, name).shape)
               for name, value in updates.items()}
    shape = data.xipos.shape
    impulse = np.asarray(result.body_impulse, data.dtype).reshape(shape)
    angular = np.asarray(result.angular_impulse, data.dtype).reshape(shape)
    # no load from a kept row, nor from a row whose step left a non-finite particle, cloth node or impulse
    quiet = bad | diverged({'mpm_valid': data.mpm_valid, **updates}) | _carried.nonfinite(impulse, angular)
    load = _rigid.commit(model, data, _joined.keep(impulse, 0, quiet), _joined.keep(angular, 0, quiet), dt)
    # a kept row keeps its particles, cloth and reaction (every output is also read, so the batch holds them)
    updates = {name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()}
    return data.replace(**updates, qfrc_coupling=_joined.keep(load['qfrc_coupling'], 0, quiet))


def declare(sim, *, mpm, cloth, origin, spacing, grid_shape, face, sample_face, barycentric, friction, bindings,
            weights, local_offset, stiffness, damping, normal_limit=np.inf, active=True):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the mpm-cloth-rigid step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {**_carried.nodes('mpm-cloth-rigid', 'mpm', mpm, nenv, dtype, PARTICLES),
               **_carried.nodes('mpm-cloth-rigid', 'cloth', cloth, nenv, dtype, CLOTH)}
    initial['cloth_reaction'] = np.zeros_like(initial['cloth_position'])
    spec, initial['qfrc_coupling'] = _rigid.state(nenv, sim._model.nv, dtype)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: mpm-cloth-rigid bindings must be integer (binding, 4)')
    parameters = dict(face=np.asarray(face), sample_face=np.asarray(sample_face),
                      barycentric=np.asarray(barycentric, dtype), friction=friction, bindings=bindings,
                      weights=weights, local_offset=local_offset, stiffness=stiffness, damping=damping)
    outputs = ('mpm_position', 'mpm_velocity', 'cloth_position', 'cloth_velocity', 'cloth_reaction')
    run = partial(_step, origin=tuple(map(float, np.broadcast_to(origin, (3,)))),
                  spacing=tuple(map(float, np.broadcast_to(spacing, (3,)))), grid_shape=tuple(map(int, grid_shape)),
                  parameters=parameters, options=dict(normal_limit=normal_limit, active=active), device=sim._device)
    carried = {name: value for name, value in initial.items() if name != 'qfrc_coupling'}
    item = _carried.extension('mpm_cloth_body', _rigid.PHASE, carried, outputs, run,
                              reads=(*_rigid.READS, 'cloth_reaction'), writes=_rigid.WRITES, state=(spec,))
    return item, initial
