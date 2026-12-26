"""Static ports for a wrapper around randomize_step, not a Sim registration.

Keep RandomizeConfig separate from the ordinary Model. Start with the original
segment's current=None API, then pack its result. Supply randomize_selected
and randomize_apply separately for the next call. Reorder every field together.
For a different baseline, layout or stream start a new record.

All extension names are randomize_<original>. uint32[E] sources and uint32[E,W]
words use int32 bit views. counts and history_start use int32[E,2], low then
high, reconstructed as uint64(low unsigned) | (uint64(high unsigned) << 32).
Real and boolean ports retain their original shapes and dtypes.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.io.randomization.randomize_step.static import BINDING as ORIGINAL
from neuron_sim.io.randomization.randomize_step.static import INERTIA, MATERIAL, PARAMETERS, SOURCE, parameter_shapes
from neuron_sim.types import Binding, make_data_class

STAGES = ()
_PORTS = tuple(dict.fromkeys(ORIGINAL.reads + ORIGINAL.writes))
_Batch = make_data_class(_PORTS)
_PAIRS = ('counts', 'history_start')
_WORDS = (*SOURCE[:-1], 'words')


def _field(name):
    return 'randomize_' + name


BINDING = Binding('randomize_step_adapter', tuple(map(_field, ORIGINAL.reads)), tuple(map(_field, ORIGINAL.writes)))


def unpack(model, data):
    config = model.stat['randomize_config']
    counts = data.randomize_counts.view(np.uint32).astype(np.uint64)
    return config.unpack(data, env_ids=data.randomize_env_ids.view(np.uint32),
                         episodes=data.randomize_episodes.view(np.uint32),
                         counts=counts[:, 0] | (counts[:, 1] << 32))


def _snapshot(values):
    result = {}
    for name, value in values.items():
        if value is not None:
            value = np.array(value, copy=True)
            value.flags.writeable = False
        result[name] = value
    return MappingProxyType(result)


def _check(value, shape, dtype, name):
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
        raise ValueError(f'{name}: expected {shape} {np.dtype(dtype)}')


@dataclass(frozen=True, eq=False, kw_only=True)
class RandomizeConfig:
    """Shared model for reference.run and (float32 only) kernel.build."""

    material: Mapping
    inertia: Mapping
    ranges: Mapping
    seed: int
    channel: int

    def __post_init__(self):
        for name in ('seed', 'channel'):
            value = np.asarray(getattr(self, name))
            if value.ndim or value.dtype.kind not in 'iu' or not 0 <= int(value) < 2**32:
                raise ValueError(f'invalid uint32 {name}')
            object.__setattr__(self, name, int(value))
        for name, required, optional in (
            ('material', (*MATERIAL, 'group'), {'min_timeconst'}),
            ('inertia', (*INERTIA[:3], 'reference'), {'fixed'}),
            ('ranges', PARAMETERS, set()),
        ):
            values = getattr(self, name)
            if set(values) - optional != set(required) or any(values[key] is None for key in required):
                raise ValueError(f'invalid {name} keys')
            object.__setattr__(self, name, _snapshot(values))
        mass = self.inertia['body_mass']
        friction = self.material['geom_friction']
        offsets = self.ranges['material_offset']
        if (mass.ndim != 1 or friction.ndim != 2 or offsets.ndim != 3 or not mass.size or not friction.size
                or mass.dtype not in (np.float32, np.float64)):
            raise ValueError('invalid randomization dimensions or precision')
        group = self.material['group']
        if (group.shape != (len(friction),) or group.dtype.kind not in 'iu'
                or (group < 0).any() or (group >= len(offsets)).any()):
            raise ValueError('invalid geom group')
        floor = np.asarray(self.material.get('min_timeconst', 0), mass.dtype)
        if floor.ndim or not np.isfinite(floor) or floor < 0:
            raise ValueError('invalid min_timeconst')
        if self.inertia.get('fixed') is not None:
            _check(self.inertia['fixed'], mass.shape, bool, 'fixed')
        shapes = self._real_shapes()
        del shapes['reference_inertia']
        shapes['reference'] = shapes['body_ipos']
        for name, shape in shapes.items():
            if name in PARAMETERS:
                shape = (*shape, 2)
                value = self.ranges[name]
            else:
                value = (self.material if name in MATERIAL else self.inertia)[name]
            _check(value, shape, mass.dtype, name)
            if not np.isfinite(value).all():
                raise ValueError(f'nonfinite {name}')
            if name in PARAMETERS and (value[..., 0] > value[..., 1]).any():
                raise ValueError(f'unordered {name}')

    @property
    def dtype(self):
        return self.inertia['body_mass'].dtype

    def fingerprint(self):
        """A SHA-256 digest (32 bytes) of the whole configuration.

        It covers the seed, the channel and every value of ``material``,
        ``inertia`` and ``ranges`` in sorted key order: each value's dtype,
        shape and bytes. Equal configurations give equal bytes in every
        process, so a model digest can stand on it instead of on the object.
        """
        digest = sha256(json.dumps(['seed', self.seed, 'channel', self.channel]).encode())
        for group in ('material', 'inertia', 'ranges'):
            values = getattr(self, group)
            for name in sorted(values):
                value = values[name]
                if value is None:
                    digest.update(json.dumps([group, name, None]).encode())
                    continue
                array = np.asarray(value)
                digest.update(json.dumps([group, name, array.dtype.str, array.shape]).encode())
                digest.update(array.tobytes())
        return digest.digest()

    @property
    def width(self):
        return sum(map(prod, self._parameters()))

    def _parameters(self):
        return parameter_shapes(len(self.ranges['material_offset']), len(self.inertia['body_mass']))

    def _real_shapes(self):
        geoms = len(self.material['geom_friction'])
        bodies = len(self.inertia['body_mass'])
        tensor = (bodies, 3, 3)
        shapes = (*self._parameters(), (geoms, 3), (geoms, 2), (geoms, 5), (bodies,), (bodies, 3), tensor, tensor)
        return dict(zip((*PARAMETERS, *MATERIAL, *INERTIA), shapes, strict=True))

    def _layout(self):
        layout = dict.fromkeys(_PORTS, ((), np.bool_))
        layout.update(dict.fromkeys(_WORDS, ((), np.uint32)))
        layout['words'] = ((self.width,), np.uint32)
        layout.update(dict.fromkeys(_PAIRS, ((), np.uint64)))
        layout.update({name: (shape, self.dtype) for name, shape in self._real_shapes().items()})
        return layout

    @property
    def fields(self):
        """FieldSpec tuple for the wrapper's advance StepExtension."""
        specs = []
        for name, (shape, dtype) in self._layout().items():
            kind = {'u': 'int', 'b': 'bool', 'f': 'real'}[np.dtype(dtype).kind]
            tail = (2,) if name in _PAIRS else shape
            specs.append(FieldSpec(_field(name), tail, kind, 'advance', _field(name)))
        return tuple(specs)

    def _validate(self, record):
        ids = record.get('env_ids')
        if not isinstance(ids, np.ndarray) or ids.ndim != 1 or np.unique(ids).size != ids.size:
            raise ValueError('invalid or duplicate env_ids')
        for name, (shape, dtype) in self._layout().items():
            if name in ORIGINAL.writes:
                _check(record.get(name), (ids.size, *shape), dtype, name)
        if (record['seed'] != self.seed).any() or (record['channel'] != self.channel).any():
            raise ValueError('wrong seed or channel')
        advanced = record['history_start'] + np.uint64(self.width)
        if (record['history_valid'] & (record['counts'] != advanced)).any():
            raise ValueError('stream progress disagrees with last draw')

    def pack(self, result):
        """Copy only the original writes from an output mapping or Data."""
        record = result if isinstance(result, Mapping) else vars(result)
        self._validate(record)
        fields = {}
        for name in ORIGINAL.writes:
            value = record[name]
            if name in _PAIRS:
                value = np.stack((value, value >> 32), axis=1).astype(np.uint32)
            fields[_field(name)] = value.view(np.int32).copy() if value.dtype.kind == 'u' else value.copy()
        return fields

    def unpack(self, fields, *, env_ids, episodes, counts):
        """Restore original Data against independently supplied, row-aligned sources."""
        fields = fields if isinstance(fields, Mapping) else vars(fields)
        if not isinstance(env_ids, np.ndarray) or env_ids.ndim != 1:
            raise ValueError('expected vector of env_ids')
        record = {}
        for spec in self.fields:
            name = spec.name.removeprefix('randomize_')
            value = fields.get(spec.name)
            dtype = {'int': np.int32, 'bool': np.bool_, 'real': self.dtype}[spec.kind]
            _check(value, (env_ids.size, *spec.shape), dtype, spec.name)
            if name in _PAIRS:
                pair = value.view(np.uint32).astype(np.uint64)
                value = pair[:, 0] | (pair[:, 1] << 32)
            elif name in _WORDS:
                value = value.view(np.uint32)
            record[name] = value.copy()
        self._validate(record)
        for name, expected in (('env_ids', env_ids), ('episodes', episodes), ('counts', counts)):
            _check(expected, (env_ids.size,), record[name].dtype, name)
            if not np.array_equal(record[name], expected):
                raise ValueError(f'wrong stream source or stale {name}')
        if (record['apply'] & ~record['selected']).any():
            raise ValueError('apply must be a subset of selected')
        return _Batch(nenv=env_ids.size, dtype=self.dtype, **record)
