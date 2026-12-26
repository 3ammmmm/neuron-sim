"""Frame-local row transfers for the cone solver, in flattened record units."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.shard.shard_variable_ranges import plan_variable_ranges
from neuron_sim.solver.core.cone_step.static import group_layout

OPERATOR = Operator(
    name="cone_shard_layout",
    summary="Plan frame-local constraint row transfers for the cone solver across environment shards.",
    reference=(),
    kernel=(),
    static=(),
    host=("ConeGroup", "EnvironmentRows", "ConeShardLayout", "plan_cone_shard_layout"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class ConeGroup:
    source: range
    target: range
    efc_type: int
    efc_id: int
    contact_cand: int
    active: bool


@dataclass(frozen=True)
class EnvironmentRows:
    global_env: int
    local_env: int
    fixed_source: range
    fixed_target: range
    groups: tuple[ConeGroup, ...]


@dataclass(frozen=True)
class ConeShardLayout:
    """Canonical per-environment target keys, shared even by inactive rows."""

    efc_type: tuple[int, ...]
    efc_id: tuple[int, ...]
    environments: tuple[EnvironmentRows, ...]
    padding: tuple[int, ...]


def plan_cone_shard_layout(model, data, physical_envs, mapping):
    """Map (global, local) environments without moving any Data fields.

    The fixed prefix stays in place. Whole contact groups may arrive in any
    order; the result lists them by target slot, preserving direction order.
    An all-zero contact suffix (the blank keys of a reset row) reads as the layout keys.
    Reverse source and target for force writeback. Padding has no transfers.
    """
    ranges = plan_variable_ranges(model, data.nenv, physical_envs, mapping)
    rows = make_constraint_layout(model)
    contacts = make_contact_layout(model)
    directions, pair = group_layout(model)
    widths = np.count_nonzero(directions >= 0, axis=1)
    fixed = rows.nefc_max - rows.nc
    for name in ('efc_type', 'efc_id', 'efc_active', 'contact_dim', 'contact_cand', 'contact_geom'):
        values = getattr(data, name)
        capacity = rows.nefc_max if name.startswith('efc_') else contacts.ncon_max
        tail = (2,) if name == 'contact_geom' else ()
        kind = 'b' if name == 'efc_active' else 'i'
        if values.shape != (data.nenv, capacity, *tail) or values.dtype.kind != kind:
            raise ValueError(f'invalid {name} layout')

    environments = []
    for transfer in ranges.rows.transfers:
        env = transfer.global_env
        types, ids = data.efc_type[env], data.efc_id[env]
        if not (np.array_equal(types[:fixed], rows.efc_type[:fixed])
                and np.array_equal(ids[:fixed], rows.efc_id[:fixed])):
            raise ValueError('fixed constraint identity mismatch')
        # A blank batch (Sim.reset) sets efc_type and efc_id only on the noncontact prefix. A contact suffix
        # that is all zero (no contact kind is 0) therefore means the layout keys; a suffix whose keys are
        # set must match the layout group by group.
        if not (types[fixed:].any() or ids[fixed:].any()):
            types = np.concatenate((types[:fixed], rows.efc_type[fixed:]))
            ids = np.concatenate((ids[:fixed], rows.efc_id[fixed:]))
        candidates = data.contact_cand[env]
        dims = data.contact_dim[env]
        reset = np.all(dims == 0) and np.all(candidates == -1) and not data.efc_active[env].any()
        if not reset and not np.array_equal(dims, contacts.contact_dim):
            raise ValueError('contact dimension mismatch')
        present = candidates >= 0
        selected = candidates[present]
        if np.any(candidates < -1) or np.any(selected >= pair.size) or np.unique(selected).size != selected.size:
            raise ValueError('invalid or duplicate contact candidate')
        owners = pair[selected]
        if (np.any(contacts.pair_dim[owners] != dims[present]) or
                not np.array_equal(np.sort(contacts.pair_geom[owners]), np.sort(data.contact_geom[env, present]))):
            raise ValueError('contact candidate identity mismatch')

        groups = {}
        cursor = fixed
        while cursor < rows.nefc_max:
            slot = int(ids[cursor])
            if not 0 <= slot < contacts.ncon_max or slot in groups or not widths[slot]:
                raise ValueError('invalid or repeated contact slot')
            start = int(rows.contact_efc_address[slot])
            kind = int(rows.efc_type[start])
            width = int(widths[slot])
            stop = cursor + width
            if (stop > rows.nefc_max or np.any(ids[cursor:stop] != slot)
                    or np.any(types[cursor:stop] != kind)):
                raise ValueError('broken contact group or row identity mismatch')
            active = data.efc_active[env, cursor:stop]
            if np.any(active != active[0]) or (active[0] and not present[slot]):
                raise ValueError('contact activation requires a complete group and candidate')
            groups[slot] = ConeGroup(transfer.source[cursor:stop], transfer.target[start:start + width],
                                     kind, slot, int(candidates[slot]), bool(active[0]))
            cursor = stop
        environments.append(EnvironmentRows(env, transfer.local_env, *transfer.window(0, fixed),
                                            tuple(groups[slot] for slot in sorted(groups))))
    return ConeShardLayout(tuple(map(int, rows.efc_type)), tuple(map(int, rows.efc_id)),
                           tuple(environments), ranges.padding)
