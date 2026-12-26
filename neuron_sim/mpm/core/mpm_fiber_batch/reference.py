"""Local MPM fiber-group extension. Each particle owns mpm_ngroup slots; -1 means absent.

mpm_fiber_materials rows are (axis xyz, activation, threshold, stiffness).
The material index is a parameter reference, not part of a group's identity.
"""

from dataclasses import dataclass, field
from functools import cached_property
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.mpm.core.mpm_batch_state import static as schema
from neuron_sim.mpm.core.mpm_fiber_batch.static import BINDING as BINDING
from neuron_sim.mpm.core.mpm_fiber_batch.static import AXES, FIELDS, HISTORY, IDENTITY, group_materials
from neuron_sim.mpm.core.mpm_fiber_batch.static import validate_axes as _validate_axes
from neuron_sim.mpm.core.mpm_batch_state.reference import BatchLayout
from neuron_sim.mpm.material.mpm_fiber_stress.reference import mpm_fiber_stress
from neuron_sim.mpm.core.mpm_layout import Tensor


def build(model, nenv, dtype=None):
    sizes = schema.dimensions(model)
    dtype = model.dtype if dtype is None else dtype
    count, materials = group_materials(model, dtype)
    return FiberLayout(nenv, sizes.nparticle, sizes.grid_shape, sizes.nneighbor, dtype, sizes.nplane,
                       ngroup=count, materials=materials)


@dataclass(frozen=True, kw_only=True)
class FiberLayout(BatchLayout):
    ngroup: int
    materials: np.ndarray = field(repr=False, compare=False)
    FIELDS = FIELDS
    fields = MappingProxyType({spec.name: spec for spec in FIELDS})

    @cached_property
    def exchange(self):
        tensors = {}
        for spec in self.FIELDS:
            shape = field_shapes(spec, self)[0]
            dtype = {'real': self.dtype, 'int': np.dtype(np.int32), 'bool': np.dtype(bool)}[spec.kind]
            tensors[spec.name] = Tensor(('env', *AXES[spec.name]), (self.nenv, *shape), dtype)
        return MappingProxyType(tensors)

    def _indices(self, data):
        if (data.env_id < 0).any() or np.unique(data.env_id).size != self.nenv:
            raise ValueError('invalid or duplicate environment')
        live = data.group_id != -1
        slots = data.material_slot
        if ((data.particle_id[data.particle_valid] < 0).any() or (data.group_id < -1).any()
                or (live & ~data.particle_valid[..., None]).any() or (slots[~live] != -1).any()
                or (slots[live] < 0).any() or (slots[live] >= len(self.materials)).any()):
            raise ValueError('invalid particle, group or material reference')
        particles = {(data.env_id[row], data.particle_id[row, part]): (row, part)
                     for row, part in zip(*np.nonzero(data.particle_valid), strict=True)}
        groups = {(data.env_id[row], data.particle_id[row, part], data.group_id[row, part, group]): (row, part, group)
                  for row, part, group in zip(*np.nonzero(live), strict=True)}
        if len(particles) != data.particle_valid.sum() or len(groups) != live.sum():
            raise ValueError('duplicate particle or group identity')
        return particles, groups

    def _validate(self, data):
        for name in self.fields:
            self.check(name, getattr(data, name))
        indices = self._indices(data)
        self._validate_material(data)
        return indices

    def _validate_material(self, data):
        live = data.group_id >= 0
        _validate_axes(data.reference_direction[live], data.activation[live])
        nodes = data.node_index[data.neighbor_valid]
        if (nodes < 0).any() or (nodes >= self.nnode).any():
            raise ValueError('node outside grid')

    def load(self, values, *, axes=None):
        data = super().load(values, axes=axes)
        if 'env_id' not in values:
            data.env_id[:] = np.arange(self.nenv)
        self._indices(data)
        for name in IDENTITY:
            getattr(data, name).flags.writeable = False
        live = data.group_id >= 0
        rows = self.materials[data.material_slot[live]]
        for name, initial in (('reference_direction', rows[:, :3]), ('activation', rows[:, 3])):
            if name not in values:
                getattr(data, name)[live] = initial
        for name in HISTORY:
            getattr(data, name)[~live] = 0
        self._validate_material(data)
        return data

    def migrate(self, data, target):
        """Target supplies topology and optional input overrides, never old scratch."""
        self._check_batch(data)
        if set(target) - set(IDENTITY + schema.READ_ONLY):
            raise ValueError('expected topology and inputs only')
        source = self._validate(data)
        result = self.load(target)
        destination = self._indices(result)
        missing = set(schema.READ_ONLY) - set(target) - {'particle_valid'}
        particle_inputs = {name for name in missing if schema.AXES[name][0] == 'particle'}
        overrides = {name: getattr(result, name).copy() for name in missing}
        rows = {identity: row for row, identity in enumerate(data.env_id)}
        for row, identity in enumerate(result.env_id):
            if identity in rows:
                for name in missing - particle_inputs:
                    overrides[name][row] = getattr(data, name)[rows[identity]]
        for old, new, names in zip(source, destination, (schema.STATE + tuple(particle_inputs), HISTORY), strict=True):
            for key, slot in new.items():
                if key in old:
                    for name in names:
                        value = overrides[name] if name in overrides else getattr(result, name)
                        value[slot] = getattr(data, name)[old[key]]
        for value in overrides.values():
            value.flags.writeable = False
        return result.replace(**overrides)

    def reset(self, data, mask, initial=None):
        self._validate(data)
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (self.nenv,):
            raise ValueError('expected a boolean mask of shape (nenv,)')
        target = {name: getattr(data, name) for name in IDENTITY + schema.READ_ONLY}
        fresh = self.load(target) if initial is None else self.migrate(initial, target)
        result = data.replace(**self.get(data))
        for name in IDENTITY + schema.READ_ONLY:
            getattr(result, name).flags.writeable = False
        for name in schema.STATE + schema.SCRATCH + HISTORY:
            getattr(result, name)[mask] = getattr(fresh, name)[mask]
        return result

    def _exchange(self, data):
        self._validate(data)
        return super()._exchange(data).replace(**{name: getattr(data, name).copy() for name in HISTORY})

    def response(self, data):
        self._validate(data)
        live = data.group_id >= 0
        direction = data.reference_direction.copy()
        direction[~live] = (1, 0, 0)
        rows = self.materials[data.material_slot[live]]
        threshold = np.ones_like(data.activation)
        stiffness = np.zeros_like(data.activation)
        threshold[live] = rows[:, 4]
        stiffness[live] = rows[:, 5] * data.activation[live]
        result = mpm_fiber_stress(data.deformation_gradient, data.reference_volume, data.lame_lambda,
                                  data.shear_modulus, direction, threshold, stiffness, data.node_index,
                                  data.weight_gradient, data.particle_valid, data.neighbor_valid, self.nnode)
        result.current_direction[~live] = 0
        result.stretch[~live] = 0
        return result


def run(model, data):
    result = build(model, data.nenv, data.dtype).response(data)
    return data.replace(current_direction=result.current_direction, stretch=result.stretch,
                        fiber_energy=result.fiber_energy, piola=result.first_piola, tau=result.kirchhoff,
                        slot_force=result.slot_force, grid_force=result.grid_force, material_valid=result.valid)
