"""sph_mpm_body as the step of the sph-mpm-rigid link: the operator advances particles and material points on bodies.

``Link("sph", "mpm", "rigid", sph=..., mpm=..., origin=..., spacing=..., grid_shape=..., smoothing_length=...,
reference_density=..., pressure_coefficient=..., viscosity=..., drag=..., body_id=..., boundary_local=...,
boundary_mass=..., normal_local=..., boundary_valid=..., plane_enabled=True, friction=0, distance=0)`` carries an
SPH particle set and a set of material points (``position``, ``velocity``, ``mass``, ``valid`` each) on the
operator's dense grid (``origin``, ``spacing``, ``grid_shape``); each boundary sample (env, sample) belongs to
model body ``body_id`` at the COM-local ``boundary_local`` with the outward plane normal ``normal_local``; the
other arrays are the operator's. Every step runs the operator once: the drag between the particles and the grid,
the SPH step with the body boundary, the grid contact with the body planes and the PIC advection of the material
points; nothing else acts on either set. The bodies are the model's (see ``_rigid``): the boundary reactions on
them reach the rigid step through ``qfrc_coupling``, and the operator's own body motion is not committed. The
link state holds ``sph_<field>``, ``mpm_<field>`` and ``qfrc_coupling``. The step runs on the host (reference
and simulator devices).

An environment in which a valid particle or a valid material point holds a NaN or an Inf in its position or
velocity (:func:`diverged`) does not stop the batch and puts no load on its bodies: the operator sees a finite
stand-in for it, the row keeps both sets, its ``qfrc_coupling`` is zero, ``sim.solver('coupling').diverged()``
names it and ``Sim.reset`` recovers it. A row whose bodies are not finite at the start of the step is kept the
same way (``sim.read`` shows that row of the rigid state), and a row whose step leaves a non-finite particle,
material point or body load puts no load on its bodies either. When every environment is kept the step only
clears ``qfrc_coupling``.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined, _rigid

PARTICLES = ('position', 'velocity', 'mass', 'valid')
# the carried sets and their mask fields (_carried.nonfinite_rows)
SIDES = {'sph': 'valid', 'mpm': 'valid'}


def diverged(state):
    """(env,) bool: the environments in which a valid particle or a valid material point holds a NaN or an Inf
    in its position or velocity; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, parameters, device):
    body = _rigid.bodies(model, data)
    dt = data.dtype.type(model.opt.timestep)
    bad = diverged(data) | _carried.nonfinite(body.xpos, body.xquat, body.velocity, body.omega)
    if bad.all():
        return data.replace(qfrc_coupling=np.zeros_like(data.qfrc_coupling))

    def fed(value):
        return _joined.stand_in(value, bad)

    result = ops.run('sph_mpm_body', fed(data.sph_position), fed(data.sph_velocity), fed(data.sph_mass),
                     fed(data.sph_valid), fed(data.mpm_position), fed(data.mpm_velocity), fed(data.mpm_mass),
                     fed(data.mpm_valid), dt=dt, xpos=fed(body.xpos), xquat=fed(body.xquat),
                     velocity=fed(body.velocity), omega=fed(body.omega), body_mass=body.mass, inertia=body.inertia,
                     fixed=body.fixed, device=device, **parameters)
    keys = {'sph_position': 'sph_pos', 'sph_velocity': 'sph_vel', 'mpm_position': 'mpm_pos',
            'mpm_velocity': 'mpm_vel'}
    updates = {name: np.asarray(_joined.output(result, key), data.dtype).reshape(getattr(data, name).shape)
               for name, key in keys.items()}
    shape = data.xipos.shape
    force = np.asarray(_joined.output(result, 'body_force'), data.dtype).reshape(shape)
    torque = np.asarray(_joined.output(result, 'body_torque'), data.dtype).reshape(shape)
    # no load from a kept row, nor from a row whose step left a non-finite particle, material point or load
    rows = diverged({'sph_valid': data.sph_valid, 'mpm_valid': data.mpm_valid, **updates})
    quiet = bad | rows | _carried.nonfinite(force, torque)
    load = _rigid.commit(model, data, _joined.keep(force, 0, quiet) * dt, _joined.keep(torque, 0, quiet) * dt, dt)
    # a kept row keeps its particles and material points (they are read, so the batch holds them)
    updates = {name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()}
    return data.replace(**updates, qfrc_coupling=_joined.keep(load['qfrc_coupling'], 0, quiet))


def declare(sim, *, sph, mpm, origin, spacing, grid_shape, smoothing_length, reference_density,
            pressure_coefficient, viscosity, drag, body_id, boundary_local, boundary_mass, normal_local,
            boundary_valid, plane_enabled=True, friction=0, distance=0):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the sph-mpm-rigid step runs on the host; device "trainium" '
                                  'has '
                                  'no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {**_carried.nodes('sph-mpm-rigid', 'sph', sph, nenv, dtype, PARTICLES),
               **_carried.nodes('sph-mpm-rigid', 'mpm', mpm, nenv, dtype, PARTICLES)}
    spec, initial['qfrc_coupling'] = _rigid.state(nenv, sim._model.nv, dtype)
    body_id = np.asarray(body_id)
    if (body_id.ndim != 2 or len(body_id) != nenv or body_id.dtype.kind not in 'iu'
            or np.any((body_id < 0) | (body_id >= sim._model.nbody))):
        raise OptionsError(f'coupling Options.links: sph-mpm-rigid body_id must be ({nenv}, sample) model body slots')
    parameters = dict(origin=np.asarray(origin, dtype), spacing=np.asarray(spacing, dtype),
                      grid_shape=tuple(map(int, grid_shape)), smoothing_length=smoothing_length,
                      reference_density=reference_density, pressure_coefficient=pressure_coefficient,
                      viscosity=viscosity, drag=drag, body_id=body_id, boundary_local=np.asarray(boundary_local, dtype),
                      boundary_mass=np.asarray(boundary_mass, dtype), normal_local=np.asarray(normal_local, dtype),
                      boundary_valid=np.asarray(boundary_valid), plane_enabled=plane_enabled, friction=friction,
                      distance=distance)
    outputs = ('sph_position', 'sph_velocity', 'mpm_position', 'mpm_velocity')
    run = partial(_step, parameters=parameters, device=sim._device)
    carried = {name: value for name, value in initial.items() if name != 'qfrc_coupling'}
    item = _carried.extension('sph_mpm_body', _rigid.PHASE, carried, outputs, run, reads=_rigid.READS,
                              writes=_rigid.WRITES, state=(spec,))
    return item, initial
