"""cloth_pbd_binding as the step of the cloth-pbd link: the operator advances both node sets.

``Link("cloth", "pbd", cloth=..., pbd=..., bindings=..., weights=..., rest_gap=..., compliance=...,
constraint_valid=..., iterations=1)`` carries two node sets (``position``, ``velocity``, ``inv_mass``,
``valid`` each, environment axis first) and the bindings between their triangles. Every step drifts both
with their velocities, projects the bindings and recovers the velocities, as the operator does; nothing else
acts on the nodes (no cloth or PBD forces or constraints). The link state holds ``cloth_<field>`` and
``pbd_<field>``, the binding inputs as ``binding_<field>`` and the outputs ``cloth_reaction``,
``pbd_reaction``, ``binding_multiplier`` and ``binding_no_response``. The step runs on the host (reference
and simulator devices).

An environment in which a valid node of either set holds a NaN or an Inf in its position, velocity or inverse
mass, or a valid binding a non-finite multiplier (:func:`diverged`), does not stop the batch: the operator sees a
finite stand-in for it, the row keeps its nodes, reactions, multipliers and response flags, ``sim.solver('coupling')
.diverged()`` names it and ``Sim.reset`` recovers it. Both devices hold such a row the same way. When every
environment diverged the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import Implementation, StepExtension
from neuron_sim.types import Binding

NODES = ('position', 'velocity', 'inv_mass', 'valid')
INPUTS = ('weights', 'rest_gap', 'compliance', 'constraint_valid')
KINDS = {'f': 'real', 'b': 'bool', 'i': 'int'}


def no_kernel(model, G=1):
    raise NotImplementedError('the cloth-pbd binding step runs on the host (reference and simulator devices)')


def nodes(side, given, nenv, dtype):
    """The initial arrays of one node set, checked, by field name."""
    from neuron_sim.errors import OptionsError

    values = dict(given._asdict() if hasattr(given, '_asdict') else given)
    missing, unknown = sorted(set(NODES) - set(values)), sorted(set(values) - set(NODES))
    if missing or unknown:
        raise OptionsError(f'coupling Options.links: {side}: missing {missing}, unknown {unknown}')
    initial = {}
    for name in NODES:
        value = np.asarray(values[name])
        want = np.dtype(np.bool_) if name == 'valid' else dtype
        if value.dtype != want or len(value) != nenv:
            raise OptionsError(f'coupling Options.links: {side} {name} must be ({nenv}, ...) {want}')
        initial[f'{side}_{name}'] = value.copy()
    initial[f'{side}_reaction'] = np.zeros_like(initial[f'{side}_position'])
    return initial


# the node sets and their mask fields (_carried.nonfinite_rows)
SIDES = {'cloth': 'valid', 'pbd': 'valid'}


def diverged(state):
    """(env,) bool: the environments in which a valid node of the cloth or the PBD set holds a NaN or an Inf in its
    position, velocity or inverse mass, or a valid binding holds a non-finite multiplier; ``state`` is the link
    state (a mapping or the step batch)."""
    get = _carried.getter(state)
    rows = _carried.nonfinite_rows(state, SIDES)
    for side in SIDES:
        valid = np.asarray(get(f'{side}_valid'), bool)
        rows = rows | (valid & ~np.isfinite(np.asarray(get(f'{side}_inv_mass')))).any(axis=1)
    multiplier = np.asarray(get('binding_multiplier'))
    kept = np.asarray(get('binding_constraint_valid'), bool) & ~np.isfinite(multiplier).all(axis=-1)
    return rows | kept.any(axis=1)


def _step(model, data, *, bindings, iterations, device):
    from neuron_sim.coupling.deformable.cloth_pbd_binding.reference import Surface

    bad = diverged(data)
    if bad.all():
        return data

    def fed(name):
        return _joined.stand_in(getattr(data, name), bad)

    sides = [Surface(*(fed(f'{side}_{name}') for name in NODES)) for side in ('cloth', 'pbd')]
    result = ops.run('cloth_pbd_binding', data.dtype.type(model.opt.timestep), *sides, bindings,
                     *(fed('binding_' + name) for name in INPUTS), iterations=iterations, device=device)
    updates = {}
    for side, step in (('cloth', result.cloth), ('pbd', result.pbd)):
        for name in ('position', 'velocity', 'reaction'):
            updates[f'{side}_{name}'] = np.asarray(getattr(step, name), data.dtype)
    updates['binding_multiplier'] = np.asarray(result.multiplier, data.dtype)
    updates['binding_no_response'] = np.asarray(result.no_response, bool)
    # a diverged row keeps every output (every output is also read, so the batch holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, cloth, pbd, bindings, weights, rest_gap, compliance, constraint_valid, iterations=1):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the cloth-pbd binding step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    bindings = np.array(bindings)
    if bindings.ndim != 3 or bindings.shape[1:] != (2, 3) or bindings.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: cloth-pbd bindings must be integer (C, 2, 3)')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise OptionsError('coupling Options.links: cloth-pbd iterations must be a nonnegative integer')
    initial = {**nodes('cloth', cloth, nenv, dtype), **nodes('pbd', pbd, nenv, dtype)}
    shape = (nenv, len(bindings))
    for name, value, tail in (('weights', weights, (2, 3)), ('rest_gap', rest_gap, (3,)),
                              ('compliance', compliance, ()), ('constraint_valid', constraint_valid, ())):
        value = np.asarray(value)
        want = np.dtype(np.bool_) if name == 'constraint_valid' else dtype
        if value.shape != (*shape, *tail) or value.dtype != want:
            raise OptionsError(f'coupling Options.links: cloth-pbd {name} must be {(*shape, *tail)} {want}')
        initial['binding_' + name] = value.copy()
    initial['binding_multiplier'] = np.zeros((*shape, 3), dtype)
    initial['binding_no_response'] = np.zeros(shape, bool)
    outputs = (*(f'{side}_{name}' for side in ('cloth', 'pbd') for name in ('position', 'velocity', 'reaction')),
               'binding_multiplier', 'binding_no_response')
    # every output is also read: a diverged row keeps them (_step), and diverged() reads the multipliers
    binding = Binding('cloth_pbd_binding', tuple(initial), outputs)
    specs = tuple(FieldSpec(name, value.shape[1:], KINDS[value.dtype.kind], 'coupling', name)
                  for name, value in initial.items())
    run = partial(_step, bindings=bindings, iterations=int(iterations), device=sim._device)
    item = StepExtension(binding, 'advance', specs,
                         implementation=Implementation(binding, run, no_kernel, host=True))
    return item, initial
