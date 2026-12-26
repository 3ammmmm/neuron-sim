"""Rebinds a committed PBD-rigid ledger to the current frame of the attached link, without applying loads.

``sim.tool('pbd_rigid_restore', previous=None, history=None, reset=None)``. ``history`` is a committed ledger
(``pbd_rigid_exchange.History``, as :func:`committed` reads it from a link), by default this link's own;
``previous`` the committed node state whose distance candidates are restored; ``reset`` the environments that
start cold. The restored ledger becomes the link's committed history (``joint_pbd_old_*``), which the next
step's exchange takes as its prior, and its ``claimed_slot`` is written to the link; environments in ``reset``
keep no claim. The restored distance candidates are returned only: the step binds the distance port from the
node state itself. The current frame is the input the next step builds from the link's committed node state
(it starts where the last step ended). ``reset`` is ``(nenv,)`` bools, an array or a list. ``previous`` must be
a committed ``pbd_step_state.StepState`` and ``history`` a ``History``; anything else (the bytes of
``pbd_restart``, the dict of another restart tool) is refused with ``ValueError``.
"""

import numpy as np

from neuron_sim.coupling.wiring import _joined
from neuron_sim.runtime.attach import write_state

_SHARED = ('link_id', 'node_id', 'rigid_id')


def _link(sim):
    solver = sim.solver('coupling')
    if solver.pair != ('pbd', 'rigid'):
        raise ValueError(f'pbd_rigid_restore needs the pbd-rigid link; attached: {_joined.attached(solver)}')
    if sim._device == 'trn':
        raise NotImplementedError('pbd_rigid_restore: the resident pbd-rigid step keeps its ledger on the device')
    return solver


def committed(solver):
    """The link's committed history, with the identities shared by every environment.

    The identities are those of the first environment with a valid kept slot (the first environment when none has
    one), as the step takes them: an environment ``Sim.reset`` recovered has no valid slot, and its reset
    identities do not stand for the environments whose history is aligned with the last step. An environment whose
    valid slots sit under other identities has no history to restore.
    """
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History

    key = pbd_rigid_step._key
    read = solver.read(*(key('old_' + name) for name in History._fields))
    old = {name: read[key('old_' + name)] for name in History._fields}
    valid = np.array(old['valid'])
    live = np.flatnonzero(valid.astype(bool).reshape(len(valid), -1).any(axis=1))
    source = int(live[0]) if live.size else 0
    for name in _SHARED:
        value = np.asarray(old[name])
        valid[~(value == value[source:source + 1]).reshape(len(value), -1).all(axis=1)] = 0
    old['valid'] = valid
    return History(**{name: old[name][source] if name in _SHARED else old[name] for name in History._fields})


def run(sim, previous=None, history=None, reset=None):
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_restore import restore
    from neuron_sim.pbd.core import pbd_step_state

    solver = _link(sim)
    if previous is not None and not isinstance(previous, pbd_step_state.StepState):
        raise ValueError('pbd_rigid_restore: previous must be a committed PBD StepState, not '
                         f'{type(previous).__name__} (a pbd_restart checkpoint is restored with that tool)')
    if history is not None and not isinstance(history, History):
        raise ValueError(f'pbd_rigid_restore: history must be a pbd_rigid_exchange.History, not {type(history).__name__}')
    reset = None if reset is None else np.asarray(reset)
    config = pbd_rigid_step._config(sim._model)
    key = pbd_rigid_step._key
    from neuron_sim.pbd.core import step_pbd

    # the current frame: the input the next step builds from the committed node state the link holds
    nodes = solver.read(*pbd_step_state.AXES)
    current = step_pbd._frame_input(config.topology, {name: np.array(value, order='C')
                                                     for name, value in nodes.items()})
    link = solver.read(*(key(name) for name in (*pbd_rigid_step._LINK, 'body_valid')))
    links = History(link_id=link[key('link_id')][0], generation=link[key('generation')],
                    node_id=link[key('link_nodes')][0], rigid_id=link[key('link_bodies')][0],
                    weights=link[key('weights')], local_anchor=link[key('local_anchor')],
                    compliance=link[key('compliance')], valid=link[key('constraint_valid')],
                    multiplier=np.zeros_like(link[key('local_anchor')]))
    if history is None:
        history = committed(solver)
    restored = restore(current, links, rigid_id=np.array(config.rigid_id, np.uint64),
                       body_valid=link[key('body_valid')], previous=previous, history=history, reset=reset)
    values = {key('old_' + name): getattr(restored.history, name) for name in History._fields}
    values[key('claimed_slot')] = restored.claimed_slot
    stored = solver.read(*values)
    write_state(sim, **{name: _stored(stored[name], value) for name, value in values.items()})
    return restored


def _stored(field, value):
    """``value`` in the layout of the link field ``field``: identities shared by every environment are broadcast,
    and 64-bit identities kept as two 32-bit words are written whole."""
    result = field.copy()
    target = result.view(np.uint64)[..., 0] if result.dtype == np.uint32 else result
    target[...] = np.broadcast_to(value, target.shape)
    return result
