"""pbd_cable_anchor as the step of the cable-pbd link: the operator advances both node sets.

``Options(Link("cable", "pbd", cable=..., pbd=..., material=..., particle=..., arc_length=..., compliance=...,
constraint_valid=..., iterations=...), variant="pbd_cable_anchor")`` carries two node sets (``position``,
``velocity``, ``inv_mass``, ``force``, ``valid`` each, environment axis first; the cable nodes in material
order with their absolute material coordinates ``material`` (env, node)) and the anchors: PBD node ``particle``
(anchor,) held at material coordinate ``arc_length`` (env, anchor) of the cable. Every step predicts both sets
from their velocities and forces, projects the anchors in order and recovers the velocities, as the operator
does; nothing else acts on the nodes. The link keeps the anchor history (``history_segment``,
``history_interval``, ``history_compliance``, ``history_valid``, ``history_multiplier``) and passes it to the
next step, so an anchor that stays on its span starts from its last multiplier. The link state holds
``cable_<field>``, ``pbd_<field>``, ``cable_material``, the anchor inputs ``anchor_arc_length``,
``anchor_compliance`` and ``anchor_constraint_valid``, the history and the outputs ``cable_reaction`` and
``pbd_reaction``. The step runs on the host (reference and simulator devices).

An environment in which a valid node of either set holds a NaN or an Inf in its position, velocity or force, or
whose kept history holds a non-finite multiplier on a valid anchor (:func:`diverged`), does not stop the batch:
the operator sees a finite stand-in for it, the row keeps its nodes, reactions and history,
``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. When every environment diverged
the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined

NODES = ('position', 'velocity', 'inv_mass', 'force', 'valid')
HISTORY = ('segment', 'interval', 'compliance', 'valid', 'multiplier')
# the carried node sets and their mask fields (_carried.nonfinite_rows)
SIDES = {'cable': 'valid', 'pbd': 'valid'}
REACTIONS = ('cable_reaction', 'pbd_reaction')


def diverged(state):
    """(env,) bool: the environments in which a valid node of the cable or the PBD set holds a NaN or an Inf in
    its position, velocity or force, or whose history holds a NaN or an Inf multiplier on a valid anchor;
    ``state`` is the link state (a mapping or the step batch)."""
    get = _carried.getter(state)
    multiplier = np.asarray(get('history_multiplier'))
    kept = np.asarray(get('history_valid'), bool) & ~np.isfinite(multiplier).all(axis=-1)
    return _carried.nonfinite_rows(state, SIDES) | kept.any(axis=1)


def _step(model, data, *, particle, iterations, device):
    from neuron_sim.coupling.deformable.pbd_cable_anchor.reference import History, Nodes

    bad = diverged(data)
    if bad.all():
        return data

    def fed(name):
        return _joined.stand_in(getattr(data, name), bad)

    dt = data.dtype.type(model.opt.timestep)
    sides = [Nodes(*(fed(f'{side}_{name}') for name in NODES)) for side in ('pbd', 'cable')]
    history = History(dt, particle, *(fed('history_' + name) for name in HISTORY))
    result = ops.run('pbd_cable_anchor', *sides, fed('cable_material'), particle, fed('anchor_arc_length'),
                     fed('anchor_compliance'), fed('anchor_constraint_valid'), dt, iterations, history,
                     device=device)
    updates = {}
    for side, step in (('pbd', result.pbd), ('cable', result.cable)):
        for name in ('position', 'velocity', 'reaction'):
            updates[f'{side}_{name}'] = np.asarray(getattr(step, name), data.dtype)
    kept = result.history
    updates.update(history_segment=np.asarray(kept.segment, np.int32),
                   history_interval=np.asarray(kept.interval, data.dtype),
                   history_compliance=np.asarray(kept.compliance, data.dtype),
                   history_valid=np.asarray(kept.valid, bool),
                   history_multiplier=np.asarray(kept.multiplier, data.dtype))
    # a diverged row keeps its nodes, reactions and history (every output is also read, so the batch holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, cable, pbd, material, particle, arc_length, compliance, constraint_valid, iterations):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the pbd_cable_anchor step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    particle = np.array(particle)
    if particle.ndim != 1 or particle.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: pbd_cable_anchor particle must be integer (anchor,)')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise OptionsError('coupling Options.links: pbd_cable_anchor iterations must be a nonnegative integer')
    initial = {**_carried.nodes('cable-pbd', 'cable', cable, nenv, dtype, NODES),
               **_carried.nodes('cable-pbd', 'pbd', pbd, nenv, dtype, NODES)}
    for side in ('cable', 'pbd'):
        initial[f'{side}_reaction'] = np.zeros_like(initial[f'{side}_position'])
    material = np.asarray(material)
    if material.dtype != dtype or material.shape != initial['cable_inv_mass'].shape:
        raise OptionsError('coupling Options.links: pbd_cable_anchor material must be '
                           f'{initial["cable_inv_mass"].shape} '
                           f'{dtype}')
    initial['cable_material'] = material.copy()
    shape = (nenv, len(particle))
    for name, value in (('arc_length', arc_length), ('compliance', compliance),
                        ('constraint_valid', constraint_valid)):
        value = np.asarray(value)
        want = np.dtype(np.bool_) if name == 'constraint_valid' else dtype
        if value.shape != shape or value.dtype != want:
            raise OptionsError(f'coupling Options.links: pbd_cable_anchor {name} must be {shape} {want}')
        initial['anchor_' + name] = value.copy()
    initial.update(history_segment=np.full(shape, -1, np.int32), history_interval=np.zeros((*shape, 2), dtype),
                   history_compliance=np.zeros(shape, dtype), history_valid=np.zeros(shape, bool),
                   history_multiplier=np.zeros((*shape, 3), dtype))
    history = tuple('history_' + name for name in HISTORY)
    outputs = (*(f'{side}_{name}' for side in ('cable', 'pbd') for name in ('position', 'velocity', 'reaction')),
               *history)
    run = partial(_step, particle=particle, iterations=int(iterations), device=sim._device)
    item = _carried.extension('pbd_cable_anchor', 'advance', initial, outputs, run, reads=(*history, *REACTIONS))
    return item, initial
