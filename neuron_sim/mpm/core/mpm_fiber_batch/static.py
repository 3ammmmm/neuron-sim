"""Local MPM fiber-group extension. Each particle owns mpm_ngroup slots; -1 means absent.

mpm_fiber_materials rows are (axis xyz, activation, threshold, stiffness).
The material index is a parameter reference, not part of a group's identity.
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.mpm.core.mpm_batch_state import static as schema
from neuron_sim.types import Binding

STAGES = ()


def _parse(model):
    names = model.names.tobytes()
    values = {}
    for slot, address in enumerate(model.name_numericadr):
        name = names[address:names.index(b'\0', address)].decode()
        if name in ('mpm_ngroup', 'mpm_fiber_materials'):
            start = model.numeric_adr[slot]
            values[name] = model.numeric_data[start:start + model.numeric_size[slot]]
    count = values.get('mpm_ngroup')
    if (count is None or count.size != 1 or not np.isfinite(count[0])
            or not 0 <= count[0] <= np.iinfo(np.int32).max or count[0] != int(count[0])):
        raise ValueError('invalid mpm_ngroup')
    rows = values.get('mpm_fiber_materials', np.empty(0)).reshape(-1, 6)
    if count[0] and not len(rows):
        raise ValueError('missing mpm_fiber_materials')
    return int(count[0]), rows


def _parameters(model):
    return model.cache(__name__, lambda: _parse(model))


def _groups(model):
    return _parameters(model)[0] if hasattr(model, 'cache') else model.ngroup


def _particles(model):
    return schema.dimensions(model).nparticle if hasattr(model, 'cache') else model.nparticle


_GROUP = (_particles, _groups)
_EXTRA = (
    ('env_id', (), 'int'), ('particle_id', (_particles,), 'int'),
    ('group_id', _GROUP, 'int'), ('material_slot', _GROUP, 'int'),
    ('reference_direction', (*_GROUP, 3), 'real'), ('activation', _GROUP, 'real'),
    ('current_direction', (*_GROUP, 3), 'real'), ('stretch', _GROUP, 'real'), ('fiber_energy', _GROUP, 'real'),
)
FIELDS = schema.FIELDS + tuple(FieldSpec(name, shape, kind, 'mpm', name, zero=-1 if kind == 'int' else 0)
                               for name, shape, kind in _EXTRA)
AXES = MappingProxyType({**schema.AXES, **{name: ('particle', 'group', 'component')[:len(shape)]
                                         for name, shape, _ in _EXTRA}})
IDENTITY = ('env_id', 'particle_id', 'group_id', 'material_slot')
HISTORY = ('reference_direction', 'activation', 'current_direction', 'stretch', 'fiber_energy')
BINDING = Binding('mpm_fiber_batch', IDENTITY + ('particle_valid', 'deformation_gradient', 'reference_volume',
                  'lame_lambda', 'shear_modulus', 'node_index', 'weight_gradient', 'neighbor_valid',
                  'reference_direction', 'activation'), HISTORY[2:] + ('piola', 'tau', 'slot_force', 'grid_force',
                                                                       'material_valid'))


def validate_axes(direction, activation):
    length = np.linalg.norm(direction, axis=-1)
    if not np.all(np.isfinite(length) & (length > 0) & (activation >= 0) & (activation <= 1)):
        raise ValueError('expected nonzero finite axis and activation in [0, 1]')


def group_materials(model, dtype=None):
    count, rows = _parameters(model)
    dtype = model.dtype if dtype is None else dtype
    materials = rows.astype(dtype, copy=True)
    validate_axes(materials[:, :3], materials[:, 3])
    if not np.isfinite(materials).all() or (materials[:, 4] <= 0).any() or (materials[:, 5] < 0).any():
        raise ValueError('invalid fiber material')
    materials.flags.writeable = False
    return count, materials
