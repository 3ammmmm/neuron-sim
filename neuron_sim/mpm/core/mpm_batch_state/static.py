"""Model-local MPM batch layout and ports. Cartesian nodes flatten in z-fastest order."""

from dataclasses import dataclass
from functools import partial
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

STAGES = ()


@dataclass(frozen=True)
class Dimensions:
    nparticle: int
    grid_shape: tuple[int, int, int]
    nneighbor: int
    nplane: int = 0

    @property
    def nnode(self):
        return prod(self.grid_shape)


def _parse(model):
    names = model.names.tobytes()
    sizes = {}
    for slot, address in enumerate(model.name_numericadr):
        name = names[address:names.index(b'\0', address)].decode()
        if name not in ('mpm_nparticle', 'mpm_grid_shape', 'mpm_nneighbor', 'mpm_nplane'):
            continue
        start = model.numeric_adr[slot]
        values = model.numeric_data[start:start + model.numeric_size[slot]]
        grid = name == 'mpm_grid_shape'
        if (values.size != (3 if grid else 1) or not np.isfinite(values).all()
                or (values < (2 if grid else 0)).any() or (values != np.floor(values)).any()):
            raise ValueError(f'invalid {name}')
        sizes[name[4:]] = tuple(map(int, values)) if grid else int(values[0])
    for key in ('nparticle', 'grid_shape', 'nneighbor'):
        if key not in sizes:
            raise ValueError(f'missing mpm_{key}')
    result = Dimensions(**sizes)
    if result.nnode > np.iinfo(np.int32).max:
        raise ValueError('node count exceeds int32 indexing')
    return result


def dimensions(model):
    return model.cache(__name__, lambda: _parse(model))


def _extent(axis, model):
    return getattr(dimensions(model) if hasattr(model, 'cache') else model, 'n' + axis)


_SIZES = {axis: partial(_extent, axis) for axis in ('particle', 'node', 'neighbor', 'plane')}
_GROUPS = (
    ('state', 'real', 'particle component', 'particle_position particle_velocity'),
    ('state', 'real', 'particle row column', 'deformation_gradient affine'),
    ('state', 'real', 'particle', 'volume_ratio plastic_ratio'),
    ('input', 'real', 'particle', 'particle_mass reference_volume lame_lambda shear_modulus bulk_modulus viscosity'),
    ('input', 'bool', 'particle', 'particle_valid'),
    ('input', 'real', 'node component', 'grid_position external_force'),
    ('input', 'real', 'plane component', 'point normal wall_velocity'),
    ('input', 'real', 'plane', 'distance friction'),
    ('input', 'bool', 'plane', 'enabled'),
    ('scratch', 'real', 'node', 'grid_mass'),
    ('scratch', 'real', 'node component', 'grid_momentum grid_force grid_velocity free_velocity impulse'),
    ('scratch', 'real', 'plane component', 'reaction'),
    ('scratch', 'real', 'particle component', 'particle_velocity_new'),
    ('scratch', 'int', 'particle neighbor', 'node_index'),
    ('scratch', 'bool', 'particle neighbor', 'neighbor_valid'),
    ('scratch', 'real', 'particle neighbor', 'weight'),
    ('scratch', 'real', 'particle neighbor component', 'weight_gradient slot_force'),
    ('scratch', 'real', 'particle row column', 'velocity_gradient piola tau stress'),
    ('scratch', 'real', 'particle', 'volume pressure'),
    ('scratch', 'bool', 'particle', 'material_valid deformation_valid flipped abnormal'),
)
AXES = MappingProxyType({name: tuple(axes.split()) for _, _, axes, names in _GROUPS for name in names.split()})
FIELDS = tuple(
    FieldSpec(name, tuple(_SIZES.get(axis, 3) for axis in AXES[name]), kind, 'mpm', name,
              zero=int(name in ('volume_ratio', 'plastic_ratio')))
    for _, kind, _, names in _GROUPS for name in names.split()
)


def _names(role):
    return tuple(name for group, _, _, names in _GROUPS if role == group for name in names.split())


STATE = _names('state')
READ_ONLY = _names('input')
SCRATCH = _names('scratch')
BINDING = Binding('mpm_batch_state', STATE, STATE + SCRATCH)
