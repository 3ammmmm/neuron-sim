"""Opt-in Cartesian SPH advance for Sim, using step-state exchange snapshots."""

from dataclasses import dataclass, field, replace
from types import ModuleType, SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import step_extension
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.sph.core import sph_step_state as step
from neuron_sim.sph.core.sph_batch_state.reference import FIELDS
from neuron_sim.types import Binding, make_data_class

_SPECS = step.fields(FIELDS)
_Snapshot = make_data_class(spec.name for spec in _SPECS)
_WIDE = {spec.name for spec in _SPECS if spec.kind == 'int' and spec.name not in step._LOCAL}
BINDING = Binding('step_sph', tuple('sph_' + name for name in step.BINDING.reads),
                  tuple('sph_' + name for name in step.BINDING.writes))


@dataclass(frozen=True)
class Config(step.Dimensions):
    """Sizes and grid parameters of one SPH particle batch (``ns.sph.Config``).

    Parameters
    ----------
    nparticle : int
        Particle slots per environment.
    capacity : int
        Cell-pair slots per environment; further cell pairs are dropped and set the overflow flag.
    nparam : int, optional
        Material parameter channels per particle, at least 2 (default 2).
    nboundary : int, optional
        Boundary samples per environment (default 0); samples need a wall.
    nwall : int, optional
        Walls per environment (default 0).
    nboundary_pair : int, optional
        Boundary sample pair slots per environment (default 0); pairs need samples.
    periodic : tuple of bool, optional
        Periodic x, y and z axes (default none); a periodic axis needs ``box_size``.
    origin : tuple of float, optional
        xyz origin of the neighbour grid (default zero).
    cell_size : float, optional
        Width of a neighbour grid cell, positive (default 1).
    viscosity : float, optional
        Viscosity of the fluid, nonnegative (default 0).
    box_size : tuple of float, optional
        xyz size of the periodic box, positive; None (default) for no box.

    Raises
    ------
    ValueError
        A size is not a nonnegative int32 integer, ``nparam`` is below 2, samples have no wall, pairs
        have no samples, or a grid parameter, the viscosity or ``box_size`` is invalid.
    """

    origin: tuple = (0., 0., 0.)
    cell_size: float = 1.
    viscosity: float = 0.
    box_size: tuple | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.box_size is not None:
            size = tuple(map(float, self.box_size))
            if len(size) != 3 or not np.isfinite(size).all() or min(size) <= 0:
                raise ValueError('invalid SPH box_size')
            object.__setattr__(self, 'box_size', size)
        elif any(self.periodic):
            raise ValueError('periodic SPH axes need box_size')
        origin = tuple(map(float, self.origin))
        width, viscosity = float(self.cell_size), float(self.viscosity)
        if len(origin) != 3 or not np.isfinite((*origin, width, viscosity)).all():
            raise ValueError('invalid SPH parameters')
        if width <= 0 or viscosity < 0:
            raise ValueError('invalid SPH grid or viscosity')
        object.__setattr__(self, 'origin', origin)
        object.__setattr__(self, 'cell_size', width)
        object.__setattr__(self, 'viscosity', viscosity)


@dataclass(frozen=True, kw_only=True)
class _Advance(step_extension.StepExtension):
    config: Config
    variants: tuple = ()
    kernel: object = field(default=None, compare=False, repr=False)


def _resident_build(model, G=1):
    advance = next(item for item in step_extension.declarations(model) if isinstance(item, _Advance))
    if advance.kernel is None or G != advance.kernel.G:
        raise ValueError('expected resident SPH with G=1')
    return advance.kernel


def _resident_advance(config, fields):
    from neuron_sim.sph.core import sph_resident

    program = sph_resident.build(config)
    leaf, = program.steps
    kernel = leaf.kernel
    if leaf.outputs != program.commits or any(port != source for port, source in leaf.inputs.items()):
        raise ValueError('expected a direct SPH advance')
    flags = (config.npair, config.capacity, config.nwall, config.nboundary_pair)
    segment = kernel.segment + '_' + ''.join(str(int(bool(size))) for size in flags)
    binding = Binding(segment, kernel.reads, kernel.writes)
    module = ModuleType(ops.label(segment, 'kernel'))
    module.BINDING = binding
    module.build = _resident_build
    registered = ops.provide(segment, 'kernel', module)
    if registered.BINDING != binding or registered.build is not _resident_build:
        raise RuntimeError(f'conflicting implementation: {module.__name__}')
    return _Advance(binding, 'advance', fields, exclusive='sph', config=config, kernel=replace(kernel, segment=segment))


def _config(model):
    for item in step_extension.declarations(model):
        if isinstance(item, _Advance):
            return item.config
    raise ValueError('SPH is not enabled')


def _variants(model):
    for item in step_extension.declarations(model):
        if isinstance(item, _Advance):
            return dict(item.variants)
    raise ValueError('SPH is not enabled')


def _field(spec, config):
    shape = field_shapes(spec, config)[0]
    if spec.name in _WIDE:
        shape += (2,)
    name = 'sph_' + spec.name
    return replace(spec, name=name, put=name, shape=shape)


def _encode(name, value):
    if name in _WIDE:
        return np.ascontiguousarray(value).reshape(*value.shape, 1).view(np.int32)
    return value


def _snapshot(data):
    values = {}
    for spec in _SPECS:
        value = getattr(data, 'sph_' + spec.name)
        if spec.name in _WIDE:
            value = value.view(np.int64)[..., 0]
        values[spec.name] = value
    return _Snapshot(data.nenv, data.dtype, **values)


def _commit(data, result):
    return data.replace(**{'sph_' + name: _encode(name, getattr(result, name)) for name in step.BINDING.writes})


def enable(sim, config: Config, initial):
    """Bind step state and cache. Refresh moving wall samples and links via write() before step()."""
    if not isinstance(config, Config):
        raise TypeError('expected an SPH Config')
    if any(config.periodic):
        raise ValueError('SPH advance requires Cartesian coordinates')
    if initial.nenv != sim._data.nenv or initial.dtype != sim._data.dtype:
        raise ValueError('incompatible SPH batch')
    step.check_layout(config, _SPECS, initial)
    fields = tuple(_field(spec, config) for spec in _SPECS)
    if sim._device == 'trn':
        advance = _resident_advance(config, fields)
    else:
        advance = _Advance(BINDING, 'advance', fields, exclusive='sph', config=config)
    values = {'sph_' + name: _encode(name, getattr(initial, name)) for name in step.BINDING.reads}
    if sim._device == 'sim':
        this = ops.own_module(__name__)
        if ops.provide(BINDING.segment, 'kernel', this) is not this:
            raise RuntimeError(f'conflicting implementation: {ops.label(BINDING.segment, "kernel")}')
    step_extension.enable(sim, advance, **values)


def read_state(sim):
    """Return a detached snapshot, including step-entry diagnostics."""
    _config(sim._model)
    if sim._device == 'trn':
        return _snapshot(SimpleNamespace(nenv=sim._data.nenv, dtype=sim._data.dtype, **step_extension.read_state(sim)))
    data = _snapshot(sim._data)
    return data.replace(**{spec.name: getattr(data, spec.name).copy() for spec in _SPECS})


def write(sim, **updates):
    """Atomically update full-batch state or inputs, never diagnostics or search history."""
    config = _config(sim._model)
    if unknown := updates.keys() - set(step.STATE + step.INPUT):
        raise ValueError(f'not writable SPH fields: {sorted(unknown)}')
    if sim._device == 'trn':
        groups = (('particle_id', 'generation', 'valid', 'next_id'), ('support', 'skin'),
                  ('boundary_valid', 'wall_id'), ('boundary_pair', 'boundary_pair_valid'))
        needed = ['sph_' + name for group in groups if not updates.keys().isdisjoint(group)
                  for name in group if name not in updates]
        fields = {**sim._data.spare['reset'], **sim.read(*needed)}
        base = _snapshot(SimpleNamespace(nenv=sim._data.nenv, dtype=sim._data.dtype, **fields))
        step.check_layout(config, _SPECS, base.replace(**updates))
        ids = np.arange(base.nenv)
        for name, value in updates.items():
            sim._store('sph_' + name, ids, _encode(name, value))
        return
    data = _snapshot(sim._data).replace(**updates)
    step.check_layout(config, _SPECS, data)
    sim._data = sim._data.replace(**{'sph_' + name: _encode(name, value).copy() for name, value in updates.items()})


def build(model, G=1):
    """Adapt the extension's namespaced int32 ports to the unchanged step-entry LocalPlan."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core import sph_step_entry

    entry = sph_step_entry.build(_config(model), G=G)

    def run(data, launch):
        snapshot = _snapshot(data)
        snapshot = snapshot.replace(periodic_pair=np.full_like(snapshot.periodic_pair, -1))
        result = entry.run(snapshot, launch)
        return _commit(data, result)

    return _conv.LocalPlan(run)
