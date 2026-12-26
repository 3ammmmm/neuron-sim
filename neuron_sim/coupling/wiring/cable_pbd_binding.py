"""cable_pbd_binding as the step of the cable-pbd link: the operator advances both node sets.

``Link("cable", "pbd", cable=..., pbd=..., bindings=..., fraction=..., weights=..., compliance=...,
constraint_valid=..., iterations=...)`` carries two node sets (``position``, ``velocity``, ``inv_mass``,
``force``, ``valid`` each, environment axis first; the cable nodes in material order) and the bindings between
cable segments and PBD triangles. Every step predicts both sets from their velocities and forces, projects the
bindings and recovers the velocities, as the operator does; nothing else acts on the nodes (no cable or PBD
forces or constraints). The link state holds ``cable_<field>`` and ``pbd_<field>``, the binding inputs as
``binding_<field>`` and the outputs ``cable_reaction``, ``cable_anchor``, ``pbd_reaction``, ``pbd_anchor``,
``binding_multiplier`` and ``binding_no_response``. The step runs on the host (reference and simulator devices).

An environment in which a valid node of either set holds a NaN or an Inf in its position, velocity or force
(:func:`diverged`) does not stop the batch: the operator sees a finite stand-in for it, every output of the row
keeps its last value, ``sim.solver('coupling').diverged()`` names it and ``Sim.reset`` recovers it. When every
environment diverged the step does not run.
"""

from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _carried, _joined
from neuron_sim.coupling.wiring.cloth_pbd_binding import KINDS
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.plan import Implementation, StepExtension
from neuron_sim.types import Binding

NODES = ('position', 'velocity', 'inv_mass', 'force', 'valid')
INPUTS = ('fraction', 'weights', 'compliance', 'constraint_valid')
# the carried node sets and their mask fields (_carried.nonfinite_rows)
SIDES = {'cable': 'valid', 'pbd': 'valid'}
OUTPUTS = (*(f'{side}_{name}' for side in ('cable', 'pbd') for name in ('position', 'velocity', 'reaction', 'anchor')),
           'binding_multiplier', 'binding_no_response')


def no_kernel(model, G=1):
    raise NotImplementedError('the cable-pbd binding step runs on the host (reference and simulator devices)')


def nodes(side, given, nenv, dtype, rows):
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
        if value.ndim == 0 or value.dtype != want or len(value) != nenv:
            raise OptionsError(f'coupling Options.links: {side} {name} must be ({nenv}, ...) {want}')
        initial[f'{side}_{name}'] = value.copy()
    _carried.check_shapes('cable-pbd', side, initial, dtype)
    initial[f'{side}_reaction'] = np.zeros_like(initial[f'{side}_position'])
    initial[f'{side}_anchor'] = np.zeros((nenv, rows, 3), dtype)
    return initial


def diverged(state):
    """(env,) bool: the environments in which a valid node of the cable or the PBD set holds a NaN or an Inf in
    its position, velocity or force; ``state`` is the link state (a mapping or the step batch)."""
    return _carried.nonfinite_rows(state, SIDES)


def _step(model, data, *, bindings, iterations, device):
    from neuron_sim.coupling.deformable.cable_pbd_binding.reference import Nodes

    bad = diverged(data)
    if bad.all():
        return data
    sides = [Nodes(*(_joined.stand_in(getattr(data, f'{side}_{name}'), bad) for name in NODES))
             for side in ('cable', 'pbd')]
    inputs = (_joined.stand_in(getattr(data, 'binding_' + name), bad) for name in INPUTS)
    result = ops.run('cable_pbd_binding', *sides, bindings, *inputs, data.dtype.type(model.opt.timestep), iterations,
                     device=device)
    updates = {}
    for side, step in (('cable', result.cable), ('pbd', result.pbd)):
        for name in ('position', 'velocity', 'reaction', 'anchor'):
            updates[f'{side}_{name}'] = np.asarray(getattr(step, name), data.dtype)
    updates['binding_multiplier'] = np.asarray(result.multiplier, data.dtype)
    updates['binding_no_response'] = np.asarray(result.no_response, bool)
    # a diverged row keeps its last values (every output is also read, so the batch holds them)
    return data.replace(**{name: _joined.keep(value, getattr(data, name), bad) for name, value in updates.items()})


def declare(sim, *, cable, pbd, bindings, fraction, weights, compliance, constraint_valid, iterations):
    """The step extension of the link and its initial arrays."""
    from neuron_sim.errors import OptionsError

    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('coupling Options.links: the cable-pbd binding step runs on the host; device '
                                  '"trainium" has no program for it')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    bindings = np.array(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise OptionsError('coupling Options.links: cable-pbd bindings must be integer (C, 5)')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise OptionsError('coupling Options.links: cable-pbd iterations must be a nonnegative integer')
    shape = (nenv, len(bindings))
    initial = {**nodes('cable', cable, nenv, dtype, shape[1]), **nodes('pbd', pbd, nenv, dtype, shape[1])}
    for name, value, tail in (('fraction', fraction, ()), ('weights', weights, (3,)),
                              ('compliance', compliance, ()), ('constraint_valid', constraint_valid, ())):
        value = np.asarray(value)
        want = np.dtype(np.bool_) if name == 'constraint_valid' else dtype
        if value.shape != (*shape, *tail) or value.dtype != want:
            raise OptionsError(f'coupling Options.links: cable-pbd {name} must be {(*shape, *tail)} {want}')
        initial['binding_' + name] = value.copy()
    initial['binding_multiplier'] = np.zeros((*shape, 3), dtype)
    initial['binding_no_response'] = np.zeros(shape, bool)
    # every field is read, the outputs too: a diverged row keeps its last outputs (_step)
    binding = Binding('cable_pbd_binding', tuple(initial), OUTPUTS)
    specs = tuple(FieldSpec(name, value.shape[1:], KINDS[value.dtype.kind], 'coupling', name)
                  for name, value in initial.items())
    run = partial(_step, bindings=bindings, iterations=int(iterations), device=sim._device)
    item = StepExtension(binding, 'advance', specs,
                         implementation=Implementation(binding, run, no_kernel, host=True))
    return item, initial
