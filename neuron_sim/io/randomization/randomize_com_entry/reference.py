"""Consume committed parameters even on draw-only and unselected rows."""

from neuron_sim.io.randomization.randomize_com_entry.static import BINDING, OVERRIDES, port
from neuron_sim.rigid.core.body_override_com_pos import reference as body_override_com_pos

__all__ = ['BINDING', 'run']


def run(model, data):
    return body_override_com_pos.run(model, data, {name: getattr(data, port(name)) for name in OVERRIDES})
