"""pbd_cloth_anchor as the step of the cloth-pbd link: the operator advances both node sets.

``Options(Link("cloth", "pbd", cloth=..., pbd=..., particle=..., face_nodes=..., weights=..., compliance=...,
constraint_valid=..., constraint_id=..., face_id=..., iterations=...), variant="pbd_cloth_anchor")`` carries two
node sets (``position``, ``velocity``, ``inv_mass``, ``valid`` and optional ``acceleration`` each, environment
axis first) and the anchors: PBD node ``particle`` held at the material point ``weights`` of the cloth triangle
``face_nodes``. Every step predicts both sets from their velocities and accelerations, projects the anchors and
recovers the velocities, as the operator does; nothing else acts on the nodes. The link keeps the anchor history
(``history_<field>`` of the operator's ``AnchorHistory``) and passes it to the next step, so an anchor that keeps
its identity, particle, face and weights starts from its last multiplier. The link state holds ``cloth_<field>``,
``pbd_<field>``, the anchor inputs ``anchor_weights``, ``anchor_compliance`` and ``anchor_constraint_valid``, the
history and the outputs ``cloth_reaction`` and ``pbd_reaction``. The step runs on the host (reference and
simulator devices).

An environment in which a valid node of either set holds a NaN or an Inf in its position, velocity or
acceleration, or whose kept history holds a non-finite multiplier on a valid anchor (:func:`diverged`), does not
stop the batch: the operator sees a finite stand-in for it, the row keeps its nodes, reactions and history,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. When every environment diverged
the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined

NODES = ('position', 'velocity', 'inv_mass', 'valid')
OPTIONAL = ('acceleration',)
IDS = ('constraint_id', 'particle', 'face_id', 'face_nodes')
HISTORY = ('constraint_id', 'particle', 'face_id', 'face_nodes', 'weights', 'compliance', 'valid', 'multiplier')
# the carried node sets and their mask fields (_carried.nonfinite_rows)
SIDES = {'cloth': 'valid', 'pbd': 'valid'}
REACTIONS = ('cloth_reaction', 'pbd_reaction')


def diverged(state):
    """(env,) bool: the environments in which a valid node of the cloth or the PBD set holds a NaN or an Inf in
    its position, velocity or acceleration, or whose history holds a NaN or an Inf multiplier on a valid anchor;
    ``state`` is the link state (a mapping or the step batch)."""
    get = _carried.getter(state)
    multiplier = np.asarray(get('history_multiplier'))
    kept = np.asarray(get('history_valid'), bool) & ~np.isfinite(multiplier).all(axis=-1)
    return _carried.nonfinite_rows(state, SIDES) | kept.any(axis=1)


def _step(model, data, *, ids, iterations, device):
    from neuron_sim.coupling.deformable.pbd_cloth_anchor.reference import AnchorHistory

    bad = diverged(data)
    if bad.all():
        return data

    def fed(name):
        return _joined.stand_in(getattr(data, name), bad)

    # the anchor identities go with the stand-in history, so a stand-in row is the row it copies
    ids = _joined.stand_in(ids, bad)
    dt = data.dtype.type(model.opt.timestep)
    history = AnchorHistory(dt, *(fed('history_' + name) for name in HISTORY))
    result = ops.run('pbd_cloth_anchor', dt, fed('pbd_position'), fed('pbd_velocity'), fed('pbd_acceleration'),
                     fed('pbd_inv_mass'), fed('pbd_valid'), fed('cloth_position'), fed('cloth_velocity'),
                     fed('cloth_acceleration'), fed('cloth_inv_mass'), fed('cloth_valid'), ids['particle'],
                     ids['face_nodes'], fed('anchor_weights'), fed('anchor_compliance'),
                     fed('anchor_constraint_valid'), ids['constraint_id'], ids['face_id'], iterations, history,
                     device=device)
    updates = {}
    for side, prefix in (('pbd', ''), ('cloth', 'cloth_')):
        for name in ('position', 'velocity', 'reaction'):
            updates[f'{side}_{name}'] = np.asarray(getattr(result, prefix + name), data.dtype)
    kept = result.history
    for name in HISTORY:
        current = getattr(data, 'history_' + name)
        updates['history_' + name] = np.asarray(getattr(kept, name), current.dtype)
    # a diverged row keeps its nodes, reactions and history (every output is also read, so the batch holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, cloth, pbd, particle, face_nodes, weights, compliance, constraint_valid, constraint_id, face_id,
            iterations):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the pbd_cloth_anchor step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise OptionsError('coupling Options.links: pbd_cloth_anchor iterations must be a nonnegative integer')
    initial = {**_carried.nodes('cloth-pbd', 'cloth', cloth, nenv, dtype, NODES, OPTIONAL),
               **_carried.nodes('cloth-pbd', 'pbd', pbd, nenv, dtype, NODES, OPTIONAL)}
    for side in ('cloth', 'pbd'):
        initial[f'{side}_reaction'] = np.zeros_like(initial[f'{side}_position'])
    valid = np.asarray(constraint_valid)
    if valid.dtype != np.bool_ or valid.shape[:1] != (nenv,) or valid.ndim != 2:
        raise OptionsError(f'coupling Options.links: pbd_cloth_anchor constraint_valid must be ({nenv}, anchor) bool')
    shape = valid.shape
    ids = {}
    for name, value in (('constraint_id', constraint_id), ('particle', particle), ('face_id', face_id),
                        ('face_nodes', face_nodes)):
        value = np.asarray(value)
        tail = (3,) if name == 'face_nodes' else ()
        if value.dtype.kind not in 'iu' or value.shape not in ((*shape, *tail), (*shape[1:], *tail)):
            raise OptionsError(f'coupling Options.links: pbd_cloth_anchor {name} must be integer {(*shape, *tail)} or '
                               f'{(*shape[1:], *tail)}')
        ids[name] = np.array(np.broadcast_to(value, (*shape, *tail)), np.int32)
    for name, value, tail in (('weights', weights, (3,)), ('compliance', compliance, ())):
        value = np.asarray(value)
        if value.dtype != dtype or value.shape not in ((*shape, *tail), (*shape[1:], *tail)):
            raise OptionsError(f'coupling Options.links: pbd_cloth_anchor {name} must be {(*shape, *tail)} {dtype}')
        initial['anchor_' + name] = np.array(np.broadcast_to(value, (*shape, *tail)))
    initial['anchor_constraint_valid'] = valid.copy()
    initial.update({'history_' + name: ids[name].copy() for name in IDS})
    initial.update(history_weights=initial['anchor_weights'].copy(),
                   history_compliance=initial['anchor_compliance'].copy(), history_valid=np.zeros(shape, bool),
                   history_multiplier=np.zeros((*shape, 3), dtype))
    history = tuple('history_' + name for name in HISTORY)
    outputs = (*(f'{side}_{name}' for side in ('cloth', 'pbd') for name in ('position', 'velocity', 'reaction')),
               *history)
    run = partial(_step, ids=ids, iterations=int(iterations), device=sim._device)
    item = _carried.extension('pbd_cloth_anchor', 'advance', initial, outputs, run, reads=(*history, *REACTIONS))
    return item, initial
