"""Local, unregistered exchange for closed point-joint graphs."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding, make_data_class

STAGES = ()


@dataclass(frozen=True)
class LoopModel:
    """Static endpoint pairs and stable constraint IDs in exchange slot order.

    Parameters
    ----------
    nbody : int
        Number of bodies of the graph.
    body_id : array_like of int
        ``(nlink, 2)`` the two distinct bodies of each joint, below ``nbody``.
    joint_id : array_like of int
        ``(nlink,)`` unique stable joint IDs.
    position_iterations, velocity_iterations : int
        Rounds of the position and of the velocity recovery.

    Raises
    ------
    ValueError
        A size is not a nonnegative integer, an index is not a nonnegative int32, joint IDs repeat, or a
        joint does not join two distinct bodies of the graph.
    """

    nbody: int
    body_id: np.ndarray
    joint_id: np.ndarray
    position_iterations: int
    velocity_iterations: int

    def __post_init__(self):
        for count in (self.nbody, self.position_iterations, self.velocity_iterations):
            if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 0:
                raise ValueError('expected nonnegative integer sizes')
        for name in ('body_id', 'joint_id'):
            value = np.asarray(getattr(self, name))
            if value.dtype.kind not in 'iu' or np.any(value < 0) or np.any(value > np.iinfo(np.int32).max):
                raise ValueError(f'expected nonnegative int32 indices for {name}')
            indices = value.astype(np.int32)
            indices.flags.writeable = False
            object.__setattr__(self, name, indices)
        if self.joint_id.ndim != 1 or len(np.unique(self.joint_id)) != self.nlink:
            raise ValueError('expected unique joint IDs')
        if (self.body_id.shape != (self.nlink, 2) or np.any(self.body_id >= self.nbody)
                or np.any(self.body_id[:, 0] == self.body_id[:, 1])):
            raise ValueError('expected two distinct in-range bodies per joint')

    @property
    def nlink(self):
        """Number of joints (links) of the graph."""
        return len(self.joint_id)


STATE = ('xpos', 'xquat', 'velocity', 'omega')
INPUT = ('inv_mass', 'inv_inertia', 'fixed', 'kinematic', 'local_anchor', 'enabled')
HISTORY = ('active', 'closure', 'history_id', 'history_body_id', 'impulse', 'position_history', 'velocity_history')
BINDING = Binding('maximal_loop_step', STATE + INPUT, STATE + HISTORY + ('response', 'no_response'))

_GROUPS = (
    ('real', ('nbody', 3), 'xpos velocity omega'),
    ('real', ('nbody', 4), 'xquat'),
    ('real', ('nbody',), 'inv_mass'),
    ('real', ('nbody', 3, 3), 'inv_inertia'),
    ('bool', ('nbody',), 'fixed kinematic'),
    ('real', ('nlink', 2, 3), 'local_anchor'),
    ('bool', ('nlink',), 'enabled active closure no_response'),
    ('int', ('nlink',), 'history_id'),
    ('int', ('nlink', 2), 'history_body_id'),
    ('real', ('nlink', 3), 'impulse'),
    ('real', ('nlink', 3, 3), 'response'),
    ('real', (lambda model: model.position_iterations + 1, 'nlink', 3), 'position_history'),
    ('real', (lambda model: model.velocity_iterations + 1, 'nlink', 3), 'velocity_history'),
)
FIELDS = tuple(FieldSpec(name, shape, kind, BINDING.segment, name, zero=-1 if kind == 'int' else 0)
               for kind, shape, names in _GROUPS for name in names.split())
LoopData = make_data_class(spec.name for spec in FIELDS)


def layout(model, nenv, dtype):
    kinds = {'real': np.dtype(dtype), 'int': np.dtype(np.int32), 'bool': np.dtype(bool)}
    for spec in FIELDS:
        yield spec, (nenv, *field_shapes(spec, model)[0]), kinds[spec.kind]


def make_data(model, nenv, dtype):
    values = {spec.name: np.full(shape, spec.zero, kind) for spec, shape, kind in layout(model, nenv, dtype)}
    values['xquat'][..., 0] = 1
    return LoopData(nenv, dtype, **values)
