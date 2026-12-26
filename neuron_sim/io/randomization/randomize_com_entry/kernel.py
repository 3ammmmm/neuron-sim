"""Rebind the body override leaf without modifying the shared program."""

from dataclasses import replace

import nki.language as nl

from neuron_sim.rigid.core.body_override_com_pos import kernel as body_override_com_pos
from neuron_sim.io.randomization.randomize_com_entry.static import BINDING, port


def build(model, G=1):
    config = model.stat['randomize_config']
    if config.dtype != nl.float32:
        raise TypeError('NKI body overrides require float32')
    if len(config.inertia['body_mass']) != model.nbody:
        raise ValueError('randomized bodies must include world in model order')
    leaf = body_override_com_pos.build(model, G)
    return replace(leaf, segment=BINDING.segment, reads=BINDING.reads,
                   input_names=tuple(map(port, leaf.input_names)), _allocations={})
