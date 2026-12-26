"""Local SPH section ports; history is the previous frame in its own slot order."""

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

STAGES = ()
_FRAME = (
    ('particle_id', ('nparticle',), 'int', -1),
    ('generation', ('nparticle',), 'int', -1),
    ('valid', ('nparticle',), 'bool', 0),
    ('pos', ('nparticle', 3), 'real', 0),
    ('crossings', ('nparticle', 3), 'int', 0),
    ('mass', ('nparticle',), 'real', 0),
    ('vel', ('nparticle', 3), 'real', 0),
    ('center', ('nsection', 3), 'real', 0),
)
FRAME = tuple(name for name, *_ in _FRAME)
HISTORY = tuple('history_' + name for name in FRAME)
BINDING = Binding('sph_periodic_section', HISTORY + FRAME + ('box_size', 'normal'),
                  ('count', 'mass_flux', 'momentum_flux') + HISTORY)
FIELDS = tuple(FieldSpec(prefix + name, shape, kind, 'sph', prefix + name, zero=zero)
               for prefix in ('history_', '') for name, shape, kind, zero in _FRAME) + (
    FieldSpec('box_size', (3,), 'real', 'sph', 'box_size'),
    FieldSpec('normal', ('nsection', 3), 'int', 'sph', 'normal'),
    FieldSpec('count', ('nparticle', 'nsection'), 'int', 'sph', 'count'),
    FieldSpec('mass_flux', ('nsection',), 'real', 'sph', 'mass_flux'),
    FieldSpec('momentum_flux', ('nsection', 3), 'real', 'sph', 'momentum_flux'),
)
