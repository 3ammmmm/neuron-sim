"""Layouts shared by the TGS solve variants: contact identities, contact-only models, the carried histories."""

import numpy as np

from neuron_sim import ops
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.wiring import _pgs
from neuron_sim.types import ConstraintType


def _field(name, shape, kind='real'):
    return FieldSpec(name, (_pgs.contacts, *shape), kind, 'solve', name)


FRAME = (
    _field('tgs_frame_contact_id', (), 'int'),
    _field('tgs_frame_body', (2,), 'int'),
    _field('tgs_frame_anchor', (2, 3)),
    _field('tgs_frame_valid', (), 'bool'),
    _field('tgs_frame_frame', (3, 3)),
    _field('tgs_frame_impulse', (3,)),
    _field('tgs_frame_timestep', ()),
)
STICK = (
    _field('tgs_stick_contact_id', (), 'int'),
    _field('tgs_stick_valid', (), 'bool'),
    _field('tgs_stick_tangent', (2, 3)),
    _field('tgs_stick_offset', (2,)),
)
TRANSPORT = (
    _field('tgs_transport_contact_id', (), 'int'),
    _field('tgs_transport_valid', (), 'bool'),
    _field('tgs_transport_frame', (3, 3)),
    _field('tgs_transport_impulse', (3,)),
    _field('tgs_transport_offset', (3,)),
)


def contact_only(model, setting):
    """Refuse models with slide-limit rows: the contact variants solve contact rows only."""
    if np.any(make_constraint_layout(model).efc_type == ConstraintType.LIMIT_JOINT):
        raise NotImplementedError(f'solver options: {setting} solves contact rows only; the model has slide-limit '
                                  'rows, which only tgs_contact_joint solves together with the contacts')


def contact_ids(state):
    """Contact identity per slot (E,C): the original candidate, -1 for an invalid slot."""
    return np.where(state.valid, state.data.contact_cand, -1)


def pairs(args):
    """Body pair per slot (E,C,2) with invalid slots on body 0, and the world arms (E,C,2,3) at entry."""
    valid = args['valid']
    pair = np.where(valid[..., None], args['body'], 0)
    env = np.arange(len(valid))[:, None, None]
    arm = np.einsum('...ij,...j->...i', _math.quat_to_mat(args['xquat'])[env, pair], args['anchor'])
    return pair, arm


def frame_history(data, timestep=None):
    """The carried FrameHistory of tgs_frame_warmstart; ``timestep`` replaces the per-slot durations."""
    history = ops.reference('tgs_frame_warmstart', 'FrameHistory')
    return history(data.tgs_frame_contact_id, data.tgs_frame_body, data.tgs_frame_anchor, data.tgs_frame_valid,
                   data.tgs_frame_frame, data.tgs_frame_impulse,
                   data.tgs_frame_timestep if timestep is None else timestep)


def frame_fields(data, history):
    """State fields of a FrameHistory, in the declared types; a scalar duration is kept per live slot."""
    timestep = np.where(history.valid, np.broadcast_to(history.timestep, history.valid.shape), 0)
    values = dict(tgs_frame_contact_id=history.contact_id, tgs_frame_body=history.body,
                  tgs_frame_anchor=history.anchor, tgs_frame_valid=history.valid, tgs_frame_frame=history.frame,
                  tgs_frame_impulse=history.impulse, tgs_frame_timestep=timestep)
    return {name: np.asarray(value).astype(getattr(data, name).dtype) for name, value in values.items()}
