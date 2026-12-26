"""Query-local fields; no persistent simulation state is added."""

from typing import NamedTuple

import numpy as np

from neuron_sim.rigid.core.body_override_com_pos import static as body_override
from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
from neuron_sim.rigid.core.com_pos import static as com_pos
from neuron_sim.rigid.core.com_vel import static as com_vel
from neuron_sim.rigid.core.crb import static as crb
from neuron_sim.rigid.core.kinematics import static as kinematics
from neuron_sim.rigid.core.rne import static as rne
from neuron_sim.rigid.tendons.tendon import static as tendon
from neuron_sim.types import Binding, make_data_class

STAGES = ('mj_kinematics', 'mj_comPos', 'mj_tendon')
BINDING = Binding('dynamics_query',
                  ('cdof', 'subtree_com', 'cinert', 'qvel', 'points', 'body_ids', 'ten_J', 'site_xpos'),
                  ('jacp', 'jacr', 'mass', 'gravity', 'coriolis'))
STATE = (*kinematics.BINDING.reads, 'qvel')
RESIDENT = Binding(BINDING.segment, (*STATE, 'points', 'body_ids'), BINDING.writes)
QUERY_SHAPES = dict(points=(3,), body_ids=(), jacp=('nv', 3), jacr=('nv', 3), mass=('nv', 'nv'),
                    gravity=('nv',), coriolis=('nv',))
DERIVED = tuple(name for stage in (kinematics, com_pos, tendon, crb, com_vel, rne) for name in stage.BINDING.writes)
Frame = make_data_class((*STATE, *DERIVED, 'points', 'body_ids', *BINDING.writes))
# A query frame that also carries the per-environment body records (mass, centre of mass, inertia) the step uses.
BodyFrame = make_data_class((*STATE, *DERIVED, 'points', 'body_ids', *BINDING.writes, *OVERRIDES))


class DynamicsQuery(NamedTuple):
    jacp: np.ndarray
    jacr: np.ndarray
    mass: np.ndarray
    gravity: np.ndarray
    coriolis: np.ndarray


def body_records(model):
    """The body records the step uses in place of the model's (``body_override_com_pos.static.body_records``).

    Return ``(segment, fields)``: the segment of the declared centre-of-mass pass and the batch fields of its
    three records, in the order of ``OVERRIDES``; None when the step uses the model's own body records.

    Raises
    ------
    UnsupportedSettingError
        The declared centre-of-mass pass does not read the three records: dynamics queries do not support it.
    """
    return body_override.body_records(model)


def resident_binding(model):
    """``RESIDENT``, with the batch fields of the step's own body records added when it uses them."""
    records = body_records(model)
    if records is None:
        return RESIDENT
    return Binding(RESIDENT.segment, (*STATE, *records[1], 'points', 'body_ids'), RESIDENT.writes)
