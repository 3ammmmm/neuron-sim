# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver.py (MuJoCo 4.1.0).
# Changes: fixed candidate slots.
"""Dispatch collision families, then compact all candidates together."""

from neuron_sim import ops
from neuron_sim.runtime import layout_contact
from neuron_sim.runtime.launcher import MissingSegment
from neuron_sim.contact.core.cone_geometry.static import dispatch
from neuron_sim.contact.core.contact_assemble.static import BINDING as BINDING
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.types import Data, Model


def run(m: Model, d: Data) -> Data:
    m = m.cast(d.dtype)
    families = layout_contact.families(m)
    if not families:
        return d
    d = broadphase.run(m, d)
    ordinary, cones = dispatch(m)
    for family in families:
        if ordinary is not None and family not in ordinary:
            continue
        module = f'narrowphase_{family}'
        try:
            narrowphase = ops.locate(module, 'reference')
        except ops.MissingOperator as error:
            if not error.concerns(module, 'reference'):
                raise
            layout = layout_contact.make_contact_layout(m)
            group = next(group for group in layout.families if group.name == family)
            first, second = layout.pair_geom[group.pairs.start]
            raise MissingSegment(
                f'Missing {ops.label(module, "reference")} for geom pair ({first}, {second})') from error
        d = narrowphase.candidates(m, d)
    if cones:
        from neuron_sim.contact.convex_ccd.narrowphase_cone import reference as narrowphase_cone
        d = narrowphase_cone.candidates(m, d)
    return _contact_compact.compact(m, d)
