"""Model-local MPM state layout: stage ports, allocation and result storage, no numerical kernels.

Declare custom numerics mpm_nparticle, mpm_grid_shape (xyz node counts),
mpm_nneighbor and optionally mpm_nplane (absent means no boundary).
Shared geometry and step parameters are non-Data ports of each Stage;
material and plane parameters can vary by environment. Grid occupancy is
grid_mass > 0, not a second independently writable mask.
"""

from dataclasses import dataclass, replace
from functools import cached_property, partial
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.mpm.material.mpm_elastic_step.reference import ParticleState
from neuron_sim.mpm.core.mpm_layout import ADVECT, G2P, P2G_LOCAL, P2G, UPDATE, Layout, Stage, Tensor
from neuron_sim.types import make_data_class

OPERATOR = Operator(
    name="mpm_state_layout",
    summary="Model-local MPM state layout with stage ports, allocation and result storage.",
    reference=("DEFORM", "ELASTIC", "FLUID", "BOUNDARY", "AFFINE_P2G", "AFFINE_G2P", "QUADRATIC", "ELASTIC_STEP",
               "STAGES", "BINDINGS", "READ_ONLY", "STATE", "build", "StateLayout"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def _stage(segment, inputs, outputs):
    """Local argument[:field], with an empty field for a non-Data port."""
    pairs = []
    for port in inputs.split():
        key, separator, name = port.partition(':')
        pairs.append((key, (name or None) if separator else key))
    return Stage(segment, tuple(pairs), tuple(outputs.split()))


DEFORM = _stage('mpm_deformation_update',
                'grid_velocity node_index weight_gradient deformation_gradient dt: particle_valid neighbor_valid',
                'velocity_gradient deformation_gradient volume_ratio deformation_valid flipped')
ELASTIC = _stage('mpm_stress_scatter',
                 'deformation_gradient reference_volume lame_lambda shear_modulus node_index weight_gradient '
                 'particle_valid neighbor_valid nnode:', 'piola tau slot_force grid_force material_valid')
FLUID = _stage('mpm_fluid_stress',
               'mass:particle_mass reference_volume volume_ratio grid_velocity node_index weight_gradient dt: '
               'bulk_modulus viscosity particle_valid neighbor_valid',
               'velocity_gradient volume_ratio volume pressure stress grid_force abnormal')
BOUNDARY = _stage('mpm_grid_boundary',
                  'position:grid_position mass:grid_mass momentum:grid_momentum point normal wall_velocity '
                  'distance friction enabled', 'grid_momentum grid_velocity impulse reaction')
AFFINE_P2G = Stage('mpm_affine_particle_to_grid', (*P2G.inputs[:3], ('affine', 'affine'), *P2G.inputs[3:]), P2G.writes)
AFFINE_G2P = Stage('mpm_affine_grid_to_particle', (P2G.inputs[0], ('grid_mass', 'grid_mass'),
                                                  ('grid_velocity', 'grid_velocity'), *P2G.inputs[3:]),
                   ('particle_velocity_new', 'affine'))
QUADRATIC = Stage('mpm_quadratic_transfer', (*P2G.inputs, ('dt', None)),
                  ('node_index', 'neighbor_valid', 'weight', 'weight_gradient', *P2G.writes, *UPDATE.writes,
                   *G2P.writes, *ADVECT.writes))
_PLANES = BOUNDARY.inputs[3:]
ELASTIC_STEP = _stage('mpm_elastic_step',
                      'position:particle_position velocity:particle_velocity deformation_gradient mass:particle_mass '
                      'valid:particle_valid reference_volume lame_lambda shear_modulus origin: spacing: grid_shape: '
                      'gravity: dt: external_force point normal wall_velocity distance friction enabled',
                      'particle_position particle_velocity deformation_gradient volume_ratio volume velocity_gradient '
                      'material_valid flipped grid_mass grid_momentum grid_force free_velocity grid_velocity impulse '
                      'reaction')
STAGES = (P2G, UPDATE, G2P, ADVECT, DEFORM, ELASTIC, FLUID, BOUNDARY, AFFINE_P2G, AFFINE_G2P, QUADRATIC, ELASTIC_STEP)
BINDINGS = tuple(stage.binding for stage in STAGES)
READ_ONLY = frozenset('particle_mass particle_valid reference_volume lame_lambda shear_modulus bulk_modulus viscosity '
                      'grid_position external_force point normal wall_velocity distance friction enabled'.split())
STATE = frozenset('particle_position particle_velocity deformation_gradient volume_ratio affine'.split())


def _dimensions(model):
    names = model.names.tobytes()
    sizes = {}
    for index, address in enumerate(model.name_numericadr):
        key = names[address:names.index(b'\0', address)].decode()
        if key not in ('mpm_nparticle', 'mpm_grid_shape', 'mpm_nneighbor', 'mpm_nplane'):
            continue
        start = model.numeric_adr[index]
        values = model.numeric_data[start:start + model.numeric_size[index]]
        if (len(values) != (3 if key == 'mpm_grid_shape' else 1) or not np.isfinite(values).all()
                or (values < 0).any() or (values != np.floor(values)).any()):
            raise ValueError(f'invalid {key}')
        sizes[key] = tuple(map(int, values)) if len(values) == 3 else int(values[0])
    for key in ('mpm_nparticle', 'mpm_grid_shape', 'mpm_nneighbor'):
        if key not in sizes:
            raise ValueError(f'missing {key}')
    return StateLayout(0, sizes['mpm_nparticle'], sizes['mpm_grid_shape'], sizes['mpm_nneighbor'],
                       model.dtype, sizes.get('mpm_nplane', 0))


def _declaration(model):
    return model.cache(__name__, lambda: _dimensions(model))


def build(model, nenv, dtype=None):
    return replace(_declaration(model), nenv=nenv, dtype=model.dtype if dtype is None else dtype)


def _extent(axis, model):
    declaration = model if isinstance(model, StateLayout) else _declaration(model)
    return getattr(declaration, 'n' + axis)


_EXTENTS = {axis: partial(_extent, axis) for axis in ('particle', 'node', 'neighbor', 'plane')}


@dataclass(frozen=True)
class StateLayout(Layout):
    """Exchange is model-specific; FIELDS resolves dimensions only at allocation."""

    nplane: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.nnode > np.iinfo(np.int32).max:
            raise ValueError('node count exceeds int32 indexing')

    @cached_property
    def exchange(self):
        result = dict(super().exchange)
        sizes = dict(particle=self.nparticle, node=self.nnode, neighbor=self.nneighbor,
                     plane=self.nplane, component=3, row=3, column=3)

        def add(names, axes, dtype=self.dtype):
            labels = axes.split()
            tensor = Tensor(('env', *labels), (self.nenv, *(sizes[label] for label in labels)), np.dtype(dtype))
            for name in names.split():
                if name in result:
                    raise ValueError(f'duplicate layout field: {name}')
                result[name] = tensor

        add('weight_gradient slot_force', 'particle neighbor component')
        add('deformation_gradient velocity_gradient affine piola tau stress', 'particle row column')
        add('volume_ratio volume pressure reference_volume lame_lambda shear_modulus bulk_modulus viscosity',
            'particle')
        add('material_valid deformation_valid flipped abnormal', 'particle', bool)
        add('grid_position impulse external_force free_velocity', 'node component')
        add('point normal wall_velocity reaction', 'plane component')
        add('distance friction', 'plane')
        add('enabled', 'plane', bool)
        return MappingProxyType(result)

    @cached_property
    def fields(self):
        specs = {}
        kinds = {'b': 'bool', 'i': 'int', 'f': 'real'}
        for name, tensor in self.exchange.items():
            tail = zip(tensor.axes[1:], tensor.shape[1:], strict=True)
            shape = tuple(_EXTENTS.get(axis, size) for axis, size in tail)
            specs[name] = FieldSpec(name, shape, kinds[tensor.dtype.kind], 'mpm', name)
        return MappingProxyType(specs)

    @property
    def FIELDS(self):
        return tuple(self.fields.values())

    @cached_property
    def scratch(self):
        return frozenset(self.fields) - STATE - READ_ONLY

    @cached_property
    def data_class(self):
        return make_data_class(self.fields)

    def _empty(self, name):
        spec = self.fields[name]
        shape, _ = field_shapes(spec, self)
        return np.full((self.nenv, *shape), spec.zero, self.exchange[name].dtype)

    def load(self, values, *, axes=None):
        """Full replacement, never a patch. Omitted fields use FieldSpec.zero."""
        arrays = {}
        for name, value in values.items():
            labels = None if axes is None else axes[name]
            arrays[name] = self.check(name, value, axes=labels).copy()
        for name in self.fields:
            if name not in arrays:
                arrays[name] = self._empty(name)
            if name in READ_ONLY:
                arrays[name].flags.writeable = False
        return self.data_class(self.nenv, self.dtype, **arrays)

    def create(self):
        return self.load({})

    def _check_batch(self, data):
        if type(data) is not self.data_class:
            raise ValueError('batch belongs to a different layout')

    def get(self, data):
        self._check_batch(data)
        return {name: self.check(name, getattr(data, name)).copy() for name in self.fields}

    def begin_step(self, data):
        """Retain committed state and inputs; rebuild grid, stencils and diagnostics."""
        self._check_batch(data)
        return data.replace(**{name: self._empty(name) for name in self.scratch})

    def parameters(self, stage):
        if stage in (DEFORM, FLUID):
            return super().parameters(ADVECT)
        if stage == ELASTIC:
            return MappingProxyType({'nnode': (Tensor((), (), np.dtype(int)),)})
        if stage == QUADRATIC:
            return MappingProxyType({**super().parameters(P2G), **super().parameters(ADVECT)})
        return super().parameters(stage)

    def arguments(self, stage, data, **params):
        self._check_batch(data)
        if stage == QUADRATIC and self.nneighbor != 27:
            raise ValueError('quadratic transfer requires 27 neighbor slots')
        if stage == ELASTIC:
            if params:
                raise TypeError('nnode comes from the model')
            return {**{name: self.check(name, getattr(data, name)) for name in stage.binding.reads},
                    'nnode': self.nnode}
        args = super().arguments(stage, vars(data), **params)
        if stage == ELASTIC_STEP:
            args['state'] = ParticleState(*(args.pop(key) for key in ParticleState._fields))
            args['boundary'] = {key: args.pop(key) for key, _ in _PLANES}
        return args

    def store(self, stage, data, result):
        """Install only declared outputs, including Cartesian-to-flat P2G conversion."""
        self._check_batch(data)
        if stage not in STAGES and stage != P2G_LOCAL:
            raise ValueError('unknown MPM stage')
        if stage == ELASTIC_STEP:
            result = (*result.state, *result[1:])
        return data.replace(**self.outputs(stage, result))
