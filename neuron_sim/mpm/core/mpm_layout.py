"""MPM stage schema: exchange, logical and native tensor layouts, not a Data extension or schedule.

FieldSpec.shape is the unpadded, single-environment exchange and tile tail.
As in make_data, prepend nenv and resolve real/int/bool to dtype/int32/bool.
The put names are placeholders for absent MjData attributes (zero initial
state); get=None preserves the axes.

Layout.logical describes one environment with Cartesian nodes. exchange
is the host storage (C-order node = (x * ny + y) * nz + z). native
describes each stage before this layout reshapes outputs. P2G_LOCAL uses local read
names, float32 reals and Cartesian host outputs like P2G; kernel_ports
describes one physical launch, not a shared Data layout.
"""

from dataclasses import dataclass
from functools import cached_property
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="mpm_layout",
    summary="Standalone MPM stage schema with exchange, logical and native tensor layouts.",
    reference=("Stage", "P2G", "UPDATE", "G2P", "ADVECT", "BINDINGS", "P2G_LOCAL", "Tensor", "Layout"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True)
class Stage:
    """Ordered reference parameter -> Data name pairs; None denotes a non-Data argument."""

    segment: str
    inputs: tuple[tuple[str, str | None], ...]
    writes: tuple[str, ...]
    local_reads: bool = False

    @property
    def binding(self):
        reads = tuple(key if self.local_reads else name for key, name in self.inputs if name is not None)
        return Binding(self.segment, reads, self.writes)


P2G = Stage('mpm_particle_grid', (
    ('position', 'particle_position'), ('mass', 'particle_mass'), ('velocity', 'particle_velocity'),
    ('valid', 'particle_valid'), ('origin', None), ('spacing', None), ('grid_shape', None),
), ('grid_mass', 'grid_momentum'))
UPDATE = Stage('mpm_grid_update', (
    ('mass', 'grid_mass'), ('momentum', 'grid_momentum'), ('force', 'grid_force'),
    ('gravity', None), ('dt', None), ('mass_floor', None),
), ('grid_velocity',))
# Non-Data arguments a caller may leave out, with the value they then take.
_DEFAULTS = MappingProxyType({'mass_floor': 0.0})
G2P = Stage('mpm_grid_to_particle', (
    ('grid_velocity', 'grid_velocity'), ('node_index', 'node_index'), ('weight', 'weight'),
    ('particle_valid', 'particle_valid'), ('neighbor_valid', 'neighbor_valid'),
), ('particle_velocity_new',))
ADVECT = Stage('mpm_particle_advection', (
    ('position', 'particle_position'), ('velocity_new', 'particle_velocity_new'),
    ('dt', None), ('particle_valid', 'particle_valid'),
), ('particle_position',))
BINDINGS = tuple(stage.binding for stage in (P2G, UPDATE, G2P, ADVECT))
P2G_LOCAL = Stage('mpm_particle_to_grid', P2G.inputs, P2G.writes, local_reads=True)


@dataclass(frozen=True)
class Tensor:
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: np.dtype

    def check(self, name, value, axes):
        """Axis labels must come from the producer, not from matching extents."""
        if tuple(axes) != self.axes:
            raise ValueError(f'{name} must have axes {self.axes}')
        if not isinstance(value, np.ndarray) or value.dtype != self.dtype:
            raise TypeError(f'{name} must be a {self.dtype} array')
        if value.shape != self.shape:
            raise ValueError(f'{name} must have shape {self.shape}')
        return value


def _size(name, value, minimum=0):
    if type(value) is not int and not (isinstance(value, np.integer) and value.dtype.kind in 'iu'):
        raise TypeError(f'{name} must be an integer')
    if int(value) < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return int(value)


@dataclass(frozen=True)
class Layout:
    nenv: int
    nparticle: int
    grid_shape: tuple[int, int, int]
    nneighbor: int = 8
    dtype: np.dtype = np.dtype(np.float64)

    def __post_init__(self):
        for name in ('nenv', 'nparticle', 'nneighbor'):
            object.__setattr__(self, name, _size(name, getattr(self, name)))
        shape = tuple(_size('grid_shape', side, 2) for side in self.grid_shape)
        if len(shape) != 3:
            raise ValueError('grid_shape must have three axes')
        object.__setattr__(self, 'grid_shape', shape)
        if self.dtype is None or np.dtype(self.dtype) not in (np.dtype('float32'), np.dtype('float64')):
            raise TypeError('dtype must be float32 or float64')
        object.__setattr__(self, 'dtype', np.dtype(self.dtype))

    @property
    def nnode(self):
        return prod(self.grid_shape)

    @cached_property
    def _schema(self):
        particle = ('particle',)
        grid = ('node',)
        neighbor = (*particle, 'neighbor')
        return (
            ('particle_position', (*particle, 'component'), 'real'),
            ('particle_mass', particle, 'real'),
            ('particle_velocity', (*particle, 'component'), 'real'),
            ('particle_valid', particle, 'bool'),
            ('particle_velocity_new', (*particle, 'component'), 'real'),
            ('grid_mass', grid, 'real'),
            ('grid_momentum', (*grid, 'component'), 'real'),
            ('grid_force', (*grid, 'component'), 'real'),
            ('grid_velocity', (*grid, 'component'), 'real'),
            ('node_index', neighbor, 'int'),
            ('weight', neighbor, 'real'),
            ('neighbor_valid', neighbor, 'bool'),
        )

    @cached_property
    def exchange(self):
        sizes = dict(particle=self.nparticle, node=self.nnode, neighbor=self.nneighbor, component=3)
        types = dict(real=self.dtype, bool=np.dtype(bool), int=np.dtype(np.int32))
        return MappingProxyType({
            name: Tensor(('env', *axes), (self.nenv, *(sizes[axis] for axis in axes)), types[kind])
            for name, axes, kind in self._schema
        })

    @cached_property
    def fields(self):
        return MappingProxyType({
            name: FieldSpec(name, self.exchange[name].shape[1:], kind, 'mpm', name)
            for name, _, kind in self._schema
        })

    @cached_property
    def logical(self):
        result = {}
        for name, host in self.exchange.items():
            axes, shape = host.axes[1:], host.shape[1:]
            if axes and axes[0] == 'node':
                axes = ('x', 'y', 'z', *axes[1:])
                shape = (*self.grid_shape, *shape[1:])
            result[name] = Tensor(axes, shape, host.dtype)
        return MappingProxyType(result)

    def check(self, name, value, *, axes=None):
        host = self.exchange[name]
        return host.check(name, value, host.axes if axes is None else axes)

    def parameters(self, stage):
        """Non-field arguments and their allowed shapes after conversion."""
        real = np.dtype(np.float32) if stage == P2G_LOCAL else self.dtype
        scalar = Tensor((), (), real)
        vector = Tensor(('component',), (3,), real)
        options = {
            'origin': (vector,), 'spacing': (scalar, vector), 'gravity': (vector,),
            'grid_shape': (Tensor(('axis',), (3,), np.dtype(int)),),
            'dt': (scalar, Tensor(('env',), (self.nenv,), real)) if stage == ADVECT else (scalar,),
            'mass_floor': (scalar,),
        }
        return MappingProxyType({key: options[key] for key, name in stage.inputs if name is None})

    def native(self, stage):
        """Host arrays keyed by local argument or ordered result name."""
        ports = {}
        for key, name in stage.inputs:
            if name is not None:
                host = self.exchange[name]
                if stage == P2G_LOCAL and host.dtype.kind == 'f':
                    host = Tensor(host.axes, host.shape, np.dtype(np.float32))
                ports[key] = host
        for name in stage.writes:
            if stage in (P2G, P2G_LOCAL):
                field = self.logical[name]
                dtype = np.dtype(np.float32) if stage == P2G_LOCAL else field.dtype
                ports[name] = Tensor(('env', *field.axes), (self.nenv, *field.shape), dtype)
            else:
                ports[name] = self.exchange[name]
        return MappingProxyType(ports)

    def kernel_ports(self, G=1):
        """Local particle-to-grid build: env = batch_start + lane * G + group, widen valid to int32.

        Each launch covers 128 * G environments; padding reads environment zero.
        The run wrapper substitutes one inactive slot for an empty particle set.
        Scalar fields have an explicit unit width; grid rows are C-order nodes.
        """
        groups = _size('G', G, 1)
        ports = {}
        fields = {key: name for key, name in P2G_LOCAL.inputs if name is not None}
        fields.update((name, name) for name in P2G_LOCAL.writes)
        for key, name in fields.items():
            host = self.exchange[name]
            vector = host.axes[-1] == 'component'
            axes = ('lane', 'group', host.axes[1], 'component' if vector else 'scalar')
            shape = (128, groups, max(1, host.shape[1]), 3 if vector else 1)
            ports[key] = Tensor(axes, shape, np.dtype(np.int32 if host.dtype.kind == 'b' else np.float32))
        return MappingProxyType(ports)

    def arguments(self, stage, state, **params):
        """Bind named arrays without broadcasting. Grid dimensions come only from this layout."""
        if stage == P2G_LOCAL and self.dtype != np.float32:
            raise TypeError('the local particle-to-grid stage requires float32')
        parameters = self.parameters(stage)
        args = {}
        for key, name in stage.inputs:
            if name is not None:
                args[key] = self.check(name, state[name])
            elif key == 'grid_shape':
                args[key] = self.grid_shape
            else:
                value = np.asarray(params.pop(key) if key in params or key not in _DEFAULTS else _DEFAULTS[key],
                                   dtype=self.dtype)
                if not any(value.shape == option.shape for option in parameters[key]):
                    raise ValueError(f'invalid {key} shape')
                args[key] = value[()] if not value.ndim else value
        if params:
            raise TypeError(f'unexpected parameters: {tuple(params)}')
        return args

    def outputs(self, stage, result):
        """Validate native results before flattening P2G nodes as (x * ny + y) * nz + z."""
        if stage == P2G_LOCAL and self.dtype != np.float32:
            raise TypeError('the local particle-to-grid stage requires float32')
        values = (result,) if len(stage.writes) == 1 else result
        native = self.native(stage)
        updates = {}
        for name, value in zip(stage.writes, values, strict=True):
            if stage in (P2G, P2G_LOCAL):
                if not isinstance(value, np.ndarray) or value.shape != native[name].shape:
                    raise ValueError(f'invalid Cartesian shape for {name}')
                value = value.reshape(self.exchange[name].shape, order='C')
            updates[name] = self.check(name, value)
        return updates
