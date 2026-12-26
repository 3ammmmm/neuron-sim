"""Shared candidate contracts for the ellipsoid and cylinder families."""

from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
CAND = ('cand_dist', 'cand_pos', 'cand_frame')


def binding(name, *, writes_hit=False):
    writes = ('pair_hit', *CAND) if writes_hit else CAND
    return Binding('narrowphase_' + name, ('geom_xpos', 'geom_xmat', *writes), writes)


BINDING = binding('sdf', writes_hit=True)
