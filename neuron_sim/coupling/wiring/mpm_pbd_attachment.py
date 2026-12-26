"""Ties between MPM particles and PBD material points, projected after each step of the joined mpm-pbd link.

``target_id`` (env, link) names the MPM particle of each link by its ``particle_id``; ``bindings`` (link, K)
names distinct PBD nodes and ``weights`` (env, link, K) their barycentric weights. Both topics advance in the
step as they do alone; the projection then moves the positions both just advanced to and adds the displacement
over the step to their velocities, as the operator does. A particle takes inverse mass 1 / ``particle_mass``
(zero when massless); a PBD node that is fixed takes zero, and so do the PBD nodes of an environment the PBD
advance does not step (``enabled`` false), whose PBD state is written back unchanged. Links are named by ``constraint_id`` (env, link),
by default their slots; no history is kept between steps.

Every MPM frame carries ``particle_id`` (the elastic frame and the fiber frame both keep it), so the term always
finds the field. :func:`check` runs when the term is attached: it refuses bindings that are not distinct PBD node
slots and link arrays of the wrong kind or shape, before any step runs. The targets are checked once, at the first
step the term runs on a simulation (:func:`check_targets`): a valid link whose ``target_id`` names no active
particle of its environment's frame then (it would never tie anything) is refused. So a frame that a remesh or
resample tool, or ``sim.solver('mpm').write``, changed between attach and the first step is the one checked, and
a link may name a particle such a tool created. Particles that resampling removes later leave their links untied.

An environment that holds a non-finite position, velocity or inverse mass on a valid PBD node or an active MPM
particle (a row one of the advances let diverge) is not tied: the operator sees a finite stand-in for the row,
and both sides of the row keep the state the step gave them. The other environments are tied as usual; when
every environment is such a row the term does not run.
"""

from weakref import WeakKeyDictionary

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.pbd.wiring.common import finite_rows, merge
from neuron_sim.runtime import attach


# simulations whose targets were checked (check_targets), held weakly
_CHECKED = WeakKeyDictionary()


def check(sim, what, *, target_id, bindings, constraint_valid, **_):
    """Refuse the term ``what`` at attach (the ``finish`` of ``Sim.attach``) when its link arrays cannot tie.

    ``bindings`` must be integer ``(link, K)`` slots of the attached PBD nodes, ``K >= 1`` and distinct in each
    link; ``target_id`` integer and ``constraint_valid`` boolean, each broadcast to ``(nenv, link)``. The targets
    themselves are checked at the first step (:func:`check_targets`). Raises ``OptionsError`` (a ValueError).
    """
    _arrays(sim, what, target_id, bindings, constraint_valid)
    _CHECKED.pop(sim, None)


def _arrays(sim, what, target_id, bindings, constraint_valid):
    """``(target, valid)`` broadcast to ``(nenv, link)``, after the checks of :func:`check`."""
    from neuron_sim.errors import OptionsError
    from neuron_sim.pbd.core import step_pbd

    nodes = step_pbd.read_state(sim)['valid'].shape[1]
    table = np.asarray(bindings)
    if table.ndim != 2 or not table.shape[1] or table.dtype.kind not in 'iu':
        raise OptionsError(f'coupling Options.links: {what} bindings must be integer (link, K) PBD node slots with K '
                           '>= 1, '
                           f'got shape {table.shape} and dtype {table.dtype}')
    if (np.any(table < 0) or np.any(table >= nodes)
            or np.any(np.diff(np.sort(table, axis=1), axis=1) == 0)):
        raise OptionsError(f'coupling Options.links: {what} bindings must name distinct PBD node slots in [0, {nodes}) '
                           'in each link')
    links = (sim._data.nenv, len(table))
    target, valid = np.asarray(target_id), np.asarray(constraint_valid)
    if target.dtype.kind not in 'iu':
        raise OptionsError(f'coupling Options.links: {what} target_id must be integer MPM particle ids, got dtype '
                           f'{target.dtype}')
    if valid.dtype != np.bool_:
        raise OptionsError(f'coupling Options.links: {what} constraint_valid must be boolean, got dtype {valid.dtype}')
    try:
        return np.broadcast_to(target, links), np.broadcast_to(valid, links)
    except ValueError:
        raise OptionsError(f'coupling Options.links: {what} target_id {target.shape} and constraint_valid '
                           f'{valid.shape} '
                           f'must broadcast to (nenv, link) = {links}') from None


def check_targets(sim, what, frame, target_id, constraint_valid):
    """Refuse a valid link whose ``target_id`` names no active particle (``particle_valid``) of ``frame``, the MPM
    frame of the first step the term runs on ``sim``; later steps are not checked again. ``target_id`` and
    ``constraint_valid`` are ``(nenv, link)``.

    Raises ``OptionsError`` (a ValueError) naming the first link that fails.
    """
    from neuron_sim.errors import OptionsError

    if sim in _CHECKED:
        return
    ids, active = frame['particle_id'], frame['particle_valid'].astype(bool)
    target, valid = np.asarray(target_id), np.asarray(constraint_valid, bool)
    for env in range(len(ids)):
        wanted = target[env][valid[env]]
        found = np.isin(wanted, ids[env][active[env]])
        if not found.all():
            link = int(np.flatnonzero(valid[env])[np.argmin(found)])
            raise OptionsError(f'coupling Options.links: {what} link {link} of environment {env} names particle_id '
                               f'{int(target[env, link])}, which no active particle of the MPM frame carries; '
                               'give the particle_id of an active particle, or constraint_valid=False for '
                               'that link')
    _CHECKED[sim] = True


def entry(sim, device, *, target_id, bindings, weights, compliance, constraint_valid, iterations,
          constraint_id=None):
    frame = _joined.mpm_frame(sim, 'mpm_pbd_attachment', 'particle_position', 'particle_velocity',
                              'particle_mass', 'particle_valid', 'particle_id')
    pbd = sim.solver('pbd').read('position', 'velocity', 'inv_mass', 'fixed', 'valid', 'enabled')
    enabled = np.asarray(pbd['enabled'], bool)
    mass = frame['particle_mass']
    dtype = mass.dtype
    bindings = np.asarray(bindings)
    links = (len(mass), len(bindings))
    check_targets(sim, 'mpm_pbd_attachment', frame, np.broadcast_to(target_id, links),
                  np.broadcast_to(constraint_valid, links))
    inverse = np.divide(1, mass, out=np.zeros_like(mass), where=frame['particle_valid'] & (mass > 0))
    node_mobility = np.where(pbd['fixed'] | ~enabled[:, None], 0, pbd['inv_mass']).astype(dtype)
    bad = ~(finite_rows(frame['particle_valid'], frame['particle_position'], frame['particle_velocity'], inverse)
            & finite_rows(pbd['valid'], pbd['position'], pbd['velocity'], node_mobility))
    if bad.all():
        return None
    node_id = np.array(np.broadcast_to(np.arange(pbd['valid'].shape[1]), pbd['valid'].shape))
    if constraint_id is None:
        constraint_id = np.arange(len(bindings))

    def fed(value):
        return _joined.stand_in(value, bad)

    result = ops.run('mpm_pbd_attachment', dtype.type(sim._model.opt.timestep), fed(frame['particle_position']),
                     fed(frame['particle_velocity']), fed(inverse), fed(frame['particle_valid']),
                     fed(frame['particle_id']), fed(pbd['position']).astype(dtype),
                     fed(pbd['velocity']).astype(dtype), fed(node_mobility), fed(pbd['valid']), node_id,
                     fed(np.array(np.broadcast_to(constraint_id, links))),
                     fed(np.array(np.broadcast_to(target_id, links))), bindings,
                     fed(_joined.real(weights, (*links, bindings.shape[1]), dtype)),
                     fed(_joined.real(compliance, links, dtype)), fed(_joined.mask(constraint_valid, links)),
                     int(iterations), device=device)
    position = np.asarray(_joined.output(result, 'particle_position'), dtype)
    velocity = np.asarray(_joined.output(result, 'particle_velocity'), dtype)
    sim.solver('mpm').write(particle_position=_joined.keep(position, frame['particle_position'], bad),
                            particle_velocity=_joined.keep(velocity, frame['particle_velocity'], bad))
    stepped = enabled & ~bad
    attach.write_state(sim, pbd_position=merge(stepped, pbd['position'], _joined.output(result, 'node_position')),
                       pbd_velocity=merge(stepped, pbd['velocity'], _joined.output(result, 'node_velocity')))
    return result
