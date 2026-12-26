"""Current pose plus the three committed body parameters in model order."""

from neuron_sim.rigid.core.body_override_com_pos.static import BINDING as BODY
from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)


def port(name):
    return 'randomize_' + name if name in OVERRIDES else name


BINDING = Binding('randomize_com_entry', tuple(map(port, BODY.reads)), BODY.writes)
