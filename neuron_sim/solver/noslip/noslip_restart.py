"""Restart contract for the post-solve, pre-integration NoSlip stage."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.material.contact_material_step.static import candidate_pairs
from neuron_sim.solver.noslip.noslip_step.static import BINDING
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data, Model

OPERATOR = Operator(
    name="noslip_restart",
    summary="Restart contract for the post-solve, pre-integration NoSlip stage.",
    reference=(),
    kernel=(),
    static=("RESTORE_MAP", "INVALIDATE", "snapshot", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

RESTORE_MAP = MappingProxyType({})
INVALIDATE = BINDING.writes


def _check_layout(model, data):
    specs = layout.table(model)
    for name in ('ncon', 'contact_cand', 'contact_geom', 'contact_dim', 'contact_includemargin',
                 'contact_dist', 'contact_pos', 'contact_frame', 'cand_dist', 'cand_pos', 'cand_frame',
                 'efc_id', 'efc_type', 'efc_active'):
        spec = specs[name]
        value = getattr(data, name)
        shape, _ = layout.field_shapes(spec, model)
        kind = {'int': 'i', 'real': 'f', 'bool': 'b'}[spec.kind]
        if value.shape != (data.nenv, *shape) or value.dtype.kind != kind:
            raise ValueError(f'invalid {name} layout')


def snapshot(data: Data) -> dict:
    """Neither dry friction nor pyramidal or elliptic corrections own history."""
    return {key: getattr(data, field).copy() for key, field in RESTORE_MAP.items()}


def restore(model: Model, current: Data, history: Mapping, *, contact_env=None) -> Data:
    """Validate a freshly assembled and solved frame, never a previous stage exit.

    INVALIDATE applies to the old frame only. The main solve has already
    populated these same ports in current. Integration owns qacc_warmstart.
    Native candidates are batch-local; external references may additionally
    supply their destination environment per slot after any branch mapping.
    """
    if not isinstance(history, Mapping) or history:
        raise ValueError('NoSlip has no persistent fields; expected an empty mapping')
    _check_layout(model, current)
    contacts = make_contact_layout(model)
    rows = make_constraint_layout(model)
    shape = (current.nenv, contacts.ncon_max)
    cand = current.contact_cand
    if np.any((cand < -1) | (cand >= contacts.ncand)):
        raise ValueError('invalid local contact_cand')
    live = (cand >= 0) & (current.contact_dist < current.contact_includemargin)
    if not np.array_equal(live.sum(axis=1), current.ncon):
        raise ValueError('inconsistent ncon')
    env, slot = np.nonzero(live)
    if contact_env is not None:
        owners = np.asarray(contact_env)
        if owners.shape != shape or owners.dtype.kind not in 'iu' or np.any(owners[env, slot] != env):
            raise ValueError('invalid contact environment')
    ids = cand[env, slot]
    if np.unique(env * contacts.ncand + ids).size != ids.size:
        raise ValueError('duplicate contact candidate within environment')
    for dim, fixed in contacts.uncapped_candidates.items():
        group = np.flatnonzero(contacts.contact_dim == dim)
        if np.any(live[:, group] & (cand[:, group] != fixed)):
            raise ValueError('candidate in wrong fixed slot')
    pairs = candidate_pairs(model)[ids]
    geom = current.contact_geom[env, slot]
    expected = contacts.pair_geom[pairs]
    if (not np.array_equal(np.sort(geom, axis=1), np.sort(expected, axis=1))
            or np.any(current.contact_dim[env, slot] != contacts.contact_dim[slot])
            or np.any(contacts.pair_dim[pairs] != contacts.contact_dim[slot])):
        raise ValueError('contact identity does not match candidate')
    for field in ('dist', 'pos', 'frame'):
        if not np.array_equal(getattr(current, 'contact_' + field)[env, slot],
                              getattr(current, 'cand_' + field)[env, ids]):
            raise ValueError(f'contact_{field} does not match local candidate')
    start = rows.nefc_max - rows.nc
    # Sim.reset sets efc_type and efc_id only on the noncontact prefix and the default step does not write
    # them on contact rows. A contact suffix that is all zero (no contact kind is 0) therefore means the
    # layout keys; a suffix whose keys are set (cone groups, TGS) must match the layout.
    kinds, ids = current.efc_type[:, start:], current.efc_id[:, start:]
    blank = ~(kinds.any(axis=1) | ids.any(axis=1))[:, None]
    kinds = np.where(blank, rows.efc_type[start:], kinds)
    ids = np.where(blank, rows.efc_id[start:], ids)
    batch, local = np.nonzero(current.efc_active[:, start:])
    row = start + local
    slots = rows.efc_id[row]
    if (np.any(ids[batch, local] != slots) or np.any(kinds[batch, local] != rows.efc_type[row])
            or not live[batch, slots].all()):
        raise ValueError('active constraint refers to an invalid contact slot')
    return current
