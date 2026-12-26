"""fem_cloth_cable as the step of the fem-cloth-cable link: the operator advances the three node sets.

``Link("fem", "cloth", "cable", fem=..., cloth=..., cable=..., segments=..., fem_cable=..., cloth_cable=...,
fem_cloth=None)`` carries three node sets (``position``, ``velocity``, ``inv_mass``, ``fixed`` and optional
``internal_force``, ``external_force`` each, environment axis first; FEM nodes, cloth nodes and cable nodes
of the operator's grids) and its joints: ``segments`` (the cable edges: ``edges``, ``rest_length``,
``stiffness``, ``damping``) and ``fem_cable``, ``cloth_cable``, optional ``fem_cloth`` (``first`` and
``second`` as (nodes, weights), ``stiffness``, ``damping``, ``rest_length``), as the operator's named tuples
or as mappings of their fields. Every step samples all joints and cable edges at the start of the step and
advances the three sets once, as the operator does; nothing else acts on the nodes. ``internal_force`` and
``external_force`` are the other loads of each set: carried unchanged, zero unless given or written. The
link state holds ``<side>_<field>`` and the outputs ``fem_reaction``, ``cloth_reaction`` and ``cable_reaction``.
The step runs on the host (reference and simulator devices).

An environment in which a node of any set holds a NaN or an Inf in its position, velocity or one of its loads
(:func:`diverged`) does not stop the batch: the operator sees a finite stand-in for it, the row keeps its nodes
and reactions, ``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. When every
environment diverged the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined

NODES = ('position', 'velocity', 'inv_mass', 'fixed')
LOADS = ('internal_force', 'external_force')
SIDES = ('fem', 'cloth', 'cable')
# the sets keep no mask of padding nodes: every node counts (_carried.nonfinite_rows)
MASKS = dict.fromkeys(SIDES)
REACTIONS = tuple(f'{side}_reaction' for side in SIDES)


def diverged(state):
    """(env,) bool: the environments in which a node of the FEM, cloth or cable set holds a NaN or an Inf in its
    position, velocity, ``internal_force`` or ``external_force``; ``state`` is the link state (a mapping or the
    step batch)."""
    return _carried.nonfinite_rows(state, MASKS)


def _joint(name, value):
    from neuron_sim.errors import OptionsError

    from neuron_sim.coupling.deformable.fem_cloth_cable.reference import Binding, Joint, Segments

    fields = dict(value._asdict() if hasattr(value, '_asdict') else value)
    try:
        if name == 'segments':
            return Segments(**fields)
        first, second = (Binding(*fields.pop(side)) for side in ('first', 'second'))
        return Joint(first, second, **fields)
    except (KeyError, TypeError):
        what = ('edges, rest_length, stiffness, damping' if name == 'segments' else
                'first and second ((nodes, weights) each), stiffness, damping, rest_length')
        raise OptionsError(f'coupling Options.links: fem-cloth-cable {name} takes {what}') from None


def _step(model, data, *, joints, device):
    from neuron_sim.coupling.deformable.fem_cloth_cable.reference import Mesh

    bad = diverged(data)
    if bad.all():
        return data
    meshes = [Mesh(*(_joined.stand_in(getattr(data, f'{side}_{name}'), bad) for name in (*NODES, *LOADS)))
              for side in SIDES]
    result = ops.run('fem_cloth_cable', *meshes, joints['segments'], joints['fem_cable'], joints['cloth_cable'],
                     data.dtype.type(model.opt.timestep), fem_cloth=joints['fem_cloth'], device=device)
    updates = {}
    for side in SIDES:
        step = getattr(result, side)
        for name in ('position', 'velocity', 'reaction'):
            updates[f'{side}_{name}'] = np.asarray(getattr(step, name), data.dtype).reshape(
                getattr(data, f'{side}_position').shape)
    # a diverged row keeps its nodes and reactions (every output is also read, so the batch holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, fem, cloth, cable, segments, fem_cable, cloth_cable, fem_cloth=None):
    """The step extension of the link and its initial arrays."""
    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the fem-cloth-cable step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    initial = {}
    for side, given in zip(SIDES, (fem, cloth, cable), strict=True):
        initial.update(_carried.nodes('fem-cloth-cable', side, given, nenv, dtype, NODES, LOADS))
        initial[f'{side}_reaction'] = np.zeros_like(initial[f'{side}_position'])
    joints = {name: None if value is None else _joint(name, value)
              for name, value in (('segments', segments), ('fem_cable', fem_cable), ('cloth_cable', cloth_cable),
                                  ('fem_cloth', fem_cloth))}
    outputs = tuple(f'{side}_{name}' for side in SIDES for name in ('position', 'velocity', 'reaction'))
    run = partial(_step, joints=joints, device=sim._device)
    item = _carried.extension('fem_cloth_cable', 'advance', initial, outputs, run, reads=REACTIONS)
    return item, initial
