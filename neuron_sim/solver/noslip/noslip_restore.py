"""Plan contact-local restoration at the main-solve / noslip boundary."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime import layout, plan
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.noslip.noslip_step.static import BINDING, friction_blocks
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data

OPERATOR = Operator(
    name="noslip_restore",
    summary="Plan contact-local restoration at the boundary between the main solve and the no-slip pass.",
    reference=(),
    kernel=(),
    static=(),
    host=("NoslipRestore", "restore_noslip"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class NoslipRestore:
    """Source slots are environment-local; -1 resets and -2 leaves a row alone."""

    data: Data
    source_slot: np.ndarray
    discarded: tuple[str, ...] = BINDING.writes


def _active(model, data):
    active = (data.contact_cand >= 0) & (data.contact_dist < data.contact_includemargin)
    covered = np.zeros(active.shape[1], bool)
    for rows, normal, slot in friction_blocks(model):
        if slot is not None:
            covered[slot] = True
            active[:, slot] &= data.efc_active[:, rows].all(axis=1)
            if normal is not None:
                active[:, slot] &= data.efc_active[:, normal]
    return active & covered


def _contacts(contacts, data, env, active):
    slots = {}
    for slot in np.flatnonzero(active):
        candidate = data.contact_cand[env, slot]
        first, second = data.contact_geom[env, slot]
        dim = data.contact_dim[env, slot]
        entries = contacts.candidates.get((min(first, second), max(first, second), dim), ())
        if dim != contacts.contact_dim[slot] or not any(start <= candidate < start + width
                                                        for _, start, width in entries):
            continue
        if candidate in slots:
            raise ValueError('duplicate active contact candidate')
        slots[candidate] = slot
    return slots


def restore_noslip(model, saved, current, mask, *, contact_state=()):
    """Use fresh main-solve inputs for selected rows, live inputs elsewhere.

    Both batches use the same model and environment order. The caller supplies
    current after rebuilding selected rows, before running noslip. Only explicitly
    named contact-major StepExtension state may be copied from saved. Matching
    requires the same oriented pair, candidate, point and frame, not velocity.
    No built-in noslip output is persistent, even for unchanged contacts.
    """
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (current.nenv,):
        raise ValueError('expected a boolean mask of shape (nenv,)')
    if saved.nenv != current.nenv or saved.dtype != current.dtype:
        raise ValueError('incompatible batches')
    contacts = make_contact_layout(model)
    items = plan.declarations(model)
    # Only step extensions declare state; render chains declare none.
    specs = {spec.name: spec for item in items if isinstance(item, plan.StepExtension) for spec in item.state}
    contact_state = tuple(contact_state)
    if len(set(contact_state)) != len(contact_state) or not set(contact_state) <= specs.keys():
        raise ValueError('contact_state must name declared extension state')
    fields = layout.table(model)
    identity = ('contact_cand', 'contact_geom', 'contact_dim', 'contact_pos', 'contact_frame',
                'contact_dist', 'contact_includemargin', 'efc_active')
    kinds = {'real': current.dtype, 'int': np.int32, 'bool': np.bool_}
    for batch, names in ((saved, identity), (current, (*identity, *BINDING.reads))):
        if contact_state and getattr(type(batch), '_step_owner', None) is not items:
            raise ValueError('extension batch belongs to another model')
        for name in (*names, *contact_state):
            spec = specs[name] if name in specs else fields[name]
            shape = layout.field_shapes(spec, model)[0]
            if name in specs and shape[:1] != (contacts.ncon_max,):
                raise ValueError(f'{name}: expected a contact axis')
            value = getattr(batch, name)
            if value.shape != (batch.nenv, *shape) or value.dtype != kinds[spec.kind]:
                raise ValueError(f'{name}: incompatible shape or dtype')

    source = np.full(current.contact_cand.shape, -2, dtype=np.int32)
    source[mask] = -1
    old, new = _active(model, saved), _active(model, current)
    for env in np.flatnonzero(mask):
        previous = _contacts(contacts, saved, env, old[env])
        for candidate, slot in _contacts(contacts, current, env, new[env]).items():
            origin = previous.get(candidate)
            if origin is not None and all(np.array_equal(getattr(saved, name)[env, origin],
                                                         getattr(current, name)[env, slot])
                                          for name in ('contact_geom', 'contact_pos', 'contact_frame')):
                source[env, slot] = origin

    changes = {}
    env, slot = np.nonzero(source >= 0)
    for name in contact_state:
        result = getattr(current, name).copy()
        result[mask] = specs[name].zero
        result[env, slot] = getattr(saved, name)[env, source[env, slot]]
        changes[name] = result
    return NoslipRestore(current.replace(**changes) if changes else current, source)
