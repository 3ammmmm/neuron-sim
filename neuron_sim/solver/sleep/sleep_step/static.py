"""Standalone maximal-coordinate ports, not the reduced-coordinate Data layout."""

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

STAGES = ()

_GROUPS = (
    ('history', 'real', ('nbody', 3), 'xpos'),
    ('history', 'real', ('nbody', 4), 'xquat'),
    ('history', 'real', ('nbody', 6), 'qvel qacc_warmstart'),
    ('history', 'real', ('nbody',), 'quiet_time'),
    ('history', 'bool', ('nbody',), 'sleeping'),
    ('history', 'int', ('nbody',), 'body_island'),
    ('history', 'int', (), 'flags nisland'),
    ('event', 'bool', ('nbody',), 'wake_request'),
    ('event', 'real', ('nbody', 6), 'xfrc_applied'),
    ('event', 'bool', (), 'reset'),
    ('input', 'bool', ('nbody',), 'fixed'),
    ('input', 'real', ('nbody', 6), 'qacc'),
    ('input', 'real', ('nbody',), 'inv_mass'),
    ('input', 'real', ('nbody', 3, 3), 'inv_inertia'),
    ('input', 'int', ('nedge', 2), 'edges'),
    ('input', 'bool', ('nedge',), 'valid'),
    ('input', 'real', ('nsupport', 2, 3), 'support_xpos'),
    ('input', 'real', ('nsupport', 2, 4), 'support_xquat'),
    ('input', 'int', ('nattachment', 2), 'attachments'),
    ('input', 'real', ('nattachment', 2, 3), 'local_anchor'),
    ('input', 'bool', ('nattachment',), 'enabled'),
    ('output', 'bool', ('nbody',), 'active wake first_awake'),
    ('output', 'real', ('nbody', 6), 'solver_seed'),
)
FIELDS = tuple(FieldSpec(name, shape, kind, 'sleep_step', name,
                         zero=-1 if name in ('body_island', 'edges', 'attachments') else 0)
               for _, kind, shape, names in _GROUPS for name in names.split())


def _ports(exclude):
    return tuple(name for role, _, _, names in _GROUPS if role != exclude for name in names.split())


BINDING = Binding('sleep_step', _ports('output'), _ports('input'))
