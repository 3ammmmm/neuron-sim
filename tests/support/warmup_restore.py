"""Offline warm-up boundary for a single case, independent of the timed measurement.

Pass the configured Model and the batch precision, not a Sim's private data.
Adapters expose read(*names), reinitialize(**workspace), write(**state),
warm_up() and measure(frame). They may rebuild a batch if a public setter
does not exist. Frame binding (e.g. Cable.prepare) belongs to the adapter.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime import layout, step_extension
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.pbd.core import pbd_step_state


@dataclass(frozen=True)
class Callbacks:
    read: Callable
    reinitialize: Callable
    write: Callable
    warm_up: Callable
    measure: Callable


@dataclass(frozen=True)
class Field:
    shape: tuple
    dtype: np.dtype
    zero: int


@dataclass(frozen=True)
class Manifest:
    persistent: Mapping[str, Field]
    workspace: Mapping[str, Field]
    static: tuple[str, ...]
    fixed_rows: Mapping[str, np.ndarray]

    @property
    def restore_order(self):
        return (*self.workspace, *self.persistent)

    def fresh_workspace(self):
        values = {name: np.full(field.shape, field.zero, field.dtype) for name, field in self.workspace.items()}
        for name, prefix in self.fixed_rows.items():
            values[name][:, :len(prefix)] = prefix
        return values

    def capture(self, read):
        """Freeze even borrowed, strided arrays before a callback can mutate them."""
        values = _read(read, self.persistent)
        return MappingProxyType({name: values[name].tobytes() for name in self.persistent})

    def restore(self, callbacks, snapshot):
        """Reset scratch first: a batch rebuild can also clear persistent fields."""
        _check_keys(snapshot, self.persistent)
        state = {}
        for name, field in self.persistent.items():
            payload = snapshot[name]
            if not isinstance(payload, bytes) or len(payload) != prod(field.shape) * field.dtype.itemsize:
                raise ValueError(f'invalid snapshot: {name}')
            state[name] = np.frombuffer(payload, field.dtype).reshape(field.shape).copy()
        callbacks.reinitialize(**self.fresh_workspace())
        callbacks.write(**state)
        _compare(self.capture(callbacks.read), snapshot, 'restore')
        actual = _read(callbacks.read, self.workspace)
        for name, field in self.workspace.items():
            value = actual[name]
            if name in self.fixed_rows:
                prefix = self.fixed_rows[name]
                if not np.all(value[:, :len(prefix)] == prefix):
                    raise ValueError(f'incorrect fixed rows: {name}')
                value = value[:, len(prefix):]
            if not np.all(value == field.zero):
                raise ValueError(f'workspace not initialized: {name}')


def _check_keys(values, fields):
    missing = [name for name in fields if name not in values]
    extra = [name for name in values if name not in fields]
    if missing or extra:
        raise ValueError(f'missing fields: {missing}; unexpected fields: {extra}')


def _read(read, fields):
    values = read(*fields)
    _check_keys(values, fields)
    for name, field in fields.items():
        value = values[name]
        if not isinstance(value, np.ndarray) or value.shape != field.shape or value.dtype != field.dtype:
            raise ValueError(f'{name}: expected shape {field.shape}, dtype {field.dtype}')
    return values


def _compare(actual, expected, phase):
    changed = [name for name in expected if actual[name] != expected[name]]
    if changed:
        raise ValueError(f'{phase} mismatch: {changed}')


def build_manifest(model, nenv, dtype):
    """Resolve Data fields, preserving inputs and history but not output-only ports."""
    if type(nenv) is not int or nenv < 1 or dtype is None or np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError('expected a positive batch and float32 or float64')
    kinds = {'real': np.dtype(dtype), 'bool': np.dtype(bool), 'int': np.dtype('int32')}
    persistent, workspace = {}, {}

    def add(spec, keep):
        if spec.name in persistent or spec.name in workspace:
            raise ValueError(f'duplicate field: {spec.name}')
        shape = (nenv, *layout.field_shapes(spec, model)[0])
        target = persistent if keep else workspace
        target[spec.name] = Field(shape, kinds[spec.kind], spec.zero)

    for spec in layout.table(model).values():
        add(spec, spec.stage == 'state')
    extensions = step_extension.declarations(model)
    reads = {name for item in extensions for name in item.binding.reads}
    writes = {name for item in extensions for name in item.binding.writes}
    for item in extensions:
        for spec in item.state:
            keep = spec.name in reads or spec.name not in writes
            if item.binding.segment == 'step_pbd' and spec.name.removeprefix('pbd_') in pbd_step_state.SCRATCH:
                keep = False
            add(spec, keep)
    unknown = (reads | writes) - persistent.keys() - workspace.keys()
    if unknown:
        raise ValueError(f'missing declarations: {sorted(unknown)}')
    constraints = make_constraint_layout(model)
    fixed = constraints.ne + constraints.nf + constraints.nl
    rows = {name: getattr(constraints, name)[:fixed] for name in ('efc_type', 'efc_id')}
    static = ('opt', 'dtype', *(f'{group}.{name}' for group in ('sizes', 'arrays', 'stat')
                                for name in getattr(model, group)))
    return Manifest(MappingProxyType(persistent), MappingProxyType(workspace), static, MappingProxyType(rows))


def run_levels(manifest, initialize, *, levels=('3', '4'), frames=2):
    """Initialize each requested level separately. Return only formal frame samples."""
    levels = tuple(levels)
    if not levels or len(set(levels)) != len(levels) or not set(levels) <= {'3', '4'}:
        raise ValueError('expected distinct levels 3 and/or 4')
    if type(frames) is not int or frames < 1:
        raise ValueError('expected a positive frame count')
    baseline = None
    results = {}
    for level in levels:
        callbacks = initialize(level)
        initial = manifest.capture(callbacks.read)
        if baseline is None:
            baseline = initial
        else:
            _compare(initial, baseline, f'level {level} initial state')
        callbacks.warm_up()
        manifest.restore(callbacks, initial)
        results[level] = [callbacks.measure(frame) for frame in range(frames)]
    return results
