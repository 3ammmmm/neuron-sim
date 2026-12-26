"""Same-model routing of row-indexed NoSlip contact history between snapshots."""

from dataclasses import dataclass
from typing import Literal

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.shard.shard_state_migration import Slot, plan_migration
from neuron_sim.solver.core.solver_row_groups import make_solver_row_groups
from neuron_sim.ops.operator import Operator
from neuron_sim.types import ConstraintType as CT

OPERATOR = Operator(
    name="noslip_shard_layout",
    summary="Same-model routing of row-indexed no-slip contact history between shard snapshots.",
    reference=(),
    kernel=(),
    static=(),
    host=("ContactIdentity", "HistorySlot", "HistoryTransfer", "plan_noslip_migration"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class ContactIdentity:
    env_id: int
    contact_cand: int
    contact_geom: tuple[int, int]
    contact_dim: int
    efc_type: CT


@dataclass(frozen=True)
class HistorySlot:
    env: Slot
    contact_slot: int
    rows: tuple[int, ...]


@dataclass(frozen=True)
class HistoryTransfer:
    identity: ContactIdentity
    action: Literal['keep', 'migrate', 'initialize', 'release']
    source: HistorySlot | None
    target: HistorySlot | None


def _snapshot(shards, contacts, constraints):
    result = {}
    for shard, data in shards:
        shape = (shard.nenv, contacts.ncon_max)
        rows = (shard.nenv, constraints.nefc_max)
        for name, expected in (('contact_cand', shape), ('contact_geom', (*shape, 2)), ('contact_dim', shape),
                               ('efc_active', rows), ('efc_type', rows), ('efc_id', rows)):
            field = getattr(data, name)
            kinds = 'b' if name == 'efc_active' else 'iu'
            if field.shape != expected or field.dtype.kind not in kinds:
                raise ValueError(f'invalid {name} on core {shard.core}')
        result[shard.core] = data
    return result


def _live(snapshot, env, env_id, groups, contacts, first_contact_row):
    live = {}
    if env is None:
        return live
    data = snapshot[env.core]
    local = env.local
    # Sim.reset sets efc_type and efc_id only on the noncontact prefix and the default step does not write
    # them on contact rows. An all-zero contact suffix (no contact kind is 0) therefore means the layout keys
    # of each group; a suffix whose keys are set (cone groups, TGS) must match them.
    blank = not (data.efc_type[local, first_contact_row:].any() or data.efc_id[local, first_contact_row:].any())
    seen = set()
    for group in groups:
        span = group.rows()
        active = data.efc_active[local, span]
        if not active.any():
            continue
        slot = group.efc_id
        if not active.all() or not blank and (not (data.efc_id[local, span] == slot).all() or not (
                data.efc_type[local, span] == group.efc_type).all()):
            raise ValueError(f'inconsistent active constraint block for contact {slot}')
        candidate = int(data.contact_cand[local, slot])
        geom = tuple(map(int, data.contact_geom[local, slot]))
        dim = int(data.contact_dim[local, slot])
        entries = contacts.candidates.get((*sorted(geom), dim), ())
        if dim != group.contact_dim or not any(start <= candidate < start + width for _, start, width in entries):
            raise ValueError(f'invalid contact identity for slot {slot}')
        if candidate in seen:
            raise ValueError(f'duplicate contact_cand {candidate} in env {env_id}')
        seen.add(candidate)
        identity = ContactIdentity(env_id, candidate, geom, dim, group.efc_type)
        first = group.start + int(group.efc_type == CT.CONTACT_ELLIPTIC)
        live[identity] = HistorySlot(env, slot, tuple(range(first, group.stop)))
    return live


def plan_noslip_migration(model, before, after, *, new_ids=(), reset_ids=(), history=None):
    """Route (Shard, Data) snapshots; optionally verify all old HistorySlot -> ContactIdentity tags.

    Use separate source and destination storage. Copy rows in order, preserving
    pyramid edge pairs; initialize unmatched targets to zero. Release affects
    only old storage, even when a new contact occupies the same physical slot.
    """
    before, after = tuple(before), tuple(after)
    plan = plan_migration((shard for shard, _ in before), (shard for shard, _ in after),
                          new_ids=new_ids, reset_ids=reset_ids)
    contacts = make_contact_layout(model)
    constraints = make_solver_row_groups(model)
    groups = tuple(group for group in constraints.groups if group.efc_type in (
        CT.CONTACT_ELLIPTIC, CT.CONTACT_PYRAMIDAL))
    first_contact_row = min((group.start for group in constraints.groups if group.efc_type in (
        CT.CONTACT_FRICTIONLESS, CT.CONTACT_PYRAMIDAL, CT.CONTACT_ELLIPTIC)), default=constraints.nefc_max)
    sources = _snapshot(before, contacts, constraints)
    targets = _snapshot(after, contacts, constraints)
    routes = []
    for transfer in plan.transfers:
        old = _live(sources, transfer.source, transfer.env_id, groups, contacts, first_contact_row)
        current = _live(targets, transfer.target, transfer.env_id, groups, contacts, first_contact_row)
        for identity, target in current.items():
            source = old.pop(identity, None)
            action = 'initialize' if source is None else 'keep' if source == target else 'migrate'
            routes.append(HistoryTransfer(identity, action, source, target))
        for identity, source in old.items():
            routes.append(HistoryTransfer(identity, 'release', source, None))
    if history is not None and history != {route.source: route.identity for route in routes if route.source}:
        raise ValueError('history does not match source contact identities')
    return tuple(routes)
