"""Candidate slot contract for capsule–ellipsoid collision."""

from neuron_sim.types import Binding

STAGES = ('mj_kinematics',)
_CAND = ('cand_dist', 'cand_pos', 'cand_frame')
BINDING = Binding('narrowphase_capsule_ellipsoid', ('geom_xpos', 'geom_xmat', *_CAND), _CAND)
