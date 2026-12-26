"""Local MPM batches using the existing numerical stage adapters, without registration."""

from functools import cached_property
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.mpm.core.mpm_batch_state import static as schema
from neuron_sim.mpm.core.mpm_batch_state.static import BINDING
from neuron_sim.mpm.core.mpm_layout import ADVECT, G2P, Tensor
from neuron_sim.mpm.core.mpm_state_layout import AFFINE_G2P, QUADRATIC, StateLayout


def build(model, nenv, dtype=None):
    sizes = schema.dimensions(model)
    return BatchLayout(nenv, sizes.nparticle, sizes.grid_shape, sizes.nneighbor,
                       model.dtype if dtype is None else dtype, sizes.nplane)


class BatchLayout(StateLayout):
    FIELDS = schema.FIELDS
    fields = MappingProxyType({spec.name: spec for spec in schema.FIELDS})
    scratch = frozenset(schema.SCRATCH)

    @cached_property
    def exchange(self):
        kinds = {'real': self.dtype, 'int': np.dtype(np.int32), 'bool': np.dtype(bool)}
        return MappingProxyType({
            spec.name: Tensor(('env', *schema.AXES[spec.name]), (self.nenv, *field_shapes(spec, self)[0]),
                              kinds[spec.kind]) for spec in self.FIELDS
        })

    def _empty(self, name):
        value = super()._empty(name)
        if name == 'deformation_gradient':
            value[...] = np.eye(3, dtype=self.dtype)
        return value

    def reset(self, data, mask, initial=None):
        """Restore selected environments' history only; never restore old scratch or change inputs."""
        self._check_batch(data)
        if initial is not None:
            self._check_batch(initial)
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (self.nenv,):
            raise ValueError('expected a boolean mask of shape (nenv,)')
        changes = {}
        for name in BINDING.writes:
            value = self.check(name, getattr(data, name)).copy()
            if initial is not None and name in schema.STATE:
                value[mask] = self.check(name, getattr(initial, name))[mask]
            elif name == 'deformation_gradient':
                value[mask] = np.eye(3, dtype=self.dtype)
            else:
                value[mask] = self.fields[name].zero
            changes[name] = value
        return data.replace(**changes)

    def begin_step(self, data):
        self._check_batch(data)
        return self._exchange(data)

    def _exchange(self, data):
        history = {name: self.check(name, getattr(data, name)).copy() for name in BINDING.reads}
        return data.replace(**history, **{name: self._empty(name) for name in schema.SCRATCH})

    def commit(self, stage, data, result):
        """Store the last stage and promote recovered velocities before discarding scratch."""
        stored = self.store(stage, data, result)
        if stage in (G2P, AFFINE_G2P, ADVECT, QUADRATIC):
            active = stored.particle_valid
            if stage == QUADRATIC:
                active = active & (stored.particle_mass > 0)
            if stage == AFFINE_G2P:
                stored = stored.replace(affine=np.where(active[..., None, None], stored.affine, data.affine))
            velocity = np.where(active[..., None], stored.particle_velocity_new, stored.particle_velocity)
            stored = stored.replace(particle_velocity=velocity)
        return self.begin_step(stored)


def run(model, data):
    """Exchange a host extension batch, preserving unrelated Data fields."""
    plan = build(model, data.nenv, data.dtype)
    return plan._exchange(data)
