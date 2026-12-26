"""Shared material links and environment-first exchange buffers."""

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding, make_data_class

STAGES = ()
_INPUTS = (
    ('real', ('nnode', 3), 'position velocity'),
    ('bool', ('nnode',), 'fixed'),
    ('real', ('nbody', 3), 'xpos body_velocity omega'),
    ('real', ('nbody', 4), 'xquat'),
    ('bool', ('nbody',), 'body_fixed'),
    ('real', ('nlink',), 'stiffness damping'),
    ('bool', ('nlink',), 'active'),
)
_OUTPUTS = (
    ('int', ('nlink',), 'active_id'),
    ('real', ('nlink', 3), 'point_position point_velocity anchor_position anchor_velocity point_force'),
    ('real', ('nnode', 3), 'node_force node_reaction'),
    ('real', ('nbody', 3), 'body_force body_torque body_reaction torque_reaction'),
)


def _specs(groups):
    return tuple(FieldSpec(name, shape, kind, 'exchange', name, zero=-1 if kind == 'int' else 0)
                 for kind, shape, names in groups for name in names.split())


READS, WRITES = _specs(_INPUTS), _specs(_OUTPUTS)
FIELDS = READS + WRITES
BINDING = Binding('fem_rigid_exchange', tuple(spec.name for spec in READS), tuple(spec.name for spec in WRITES))
ExchangeData = make_data_class(BINDING.reads + BINDING.writes)


def make_data(model, nenv):
    """Start disconnected, with identity orientations and no applied loads."""
    kinds = {'real': model.dtype, 'bool': bool, 'int': np.int64}
    data = ExchangeData(nenv, model.dtype, **{
        spec.name: np.full((nenv, *field_shapes(spec, model)[0]), spec.zero, kinds[spec.kind]) for spec in FIELDS
    })
    data.xquat[..., 0] = 1
    return data


def validate(model, data):
    if data.dtype != model.dtype:
        raise TypeError('model and exchange must share precision')
    for spec in READS:
        value = getattr(data, spec.name)
        if value.shape != (data.nenv, *field_shapes(spec, model)[0]):
            raise ValueError(f'invalid shape: {spec.name}')
        if value.dtype != (bool if spec.kind == 'bool' else model.dtype):
            raise TypeError(f'invalid dtype: {spec.name}')
    for value in (data.stiffness, data.damping):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative stiffness and damping')
