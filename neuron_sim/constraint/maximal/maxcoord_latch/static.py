"""One switchable fixed pair per environment; shapes exclude the environment axis."""

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

STAGES = ()
CAPACITY = 1
NBODY = 2
NROW = 6
HISTORY = ('locked', 'ref_pos', 'ref_quat')
BINDING = Binding(
    'maxcoord_latch',
    ('xpos', 'xquat', 'local_pos', 'local_quat', 'velocity', 'omega', 'inv_inertia', 'inv_mass',
     'lock', 'beta', 'dt', 'valid', 'reset') + HISTORY,
    HISTORY + ('captured', 'released', 'error', 'relative_velocity', 'response', 'impulse',
               'velocity', 'omega', 'no_response'),
)
FIELDS = tuple(
    FieldSpec(name, shape, kind, BINDING.segment, name)
    for shape, kind, names in (
        ((NBODY, 3), 'real', ('xpos', 'local_pos', 'velocity', 'omega')),
        ((NBODY, 4), 'real', ('xquat', 'local_quat')),
        ((NBODY, 3, 3), 'real', ('inv_inertia',)),
        ((NBODY,), 'real', ('inv_mass',)),
        ((), 'real', ('beta', 'dt')),
        ((), 'bool', ('lock', 'valid', 'reset', 'locked', 'captured', 'released', 'no_response')),
        ((3,), 'real', ('ref_pos',)),
        ((4,), 'real', ('ref_quat',)),
        ((NROW,), 'real', ('error', 'relative_velocity', 'impulse')),
        ((NROW, NROW), 'real', ('response',)),
    ) for name in names
)
