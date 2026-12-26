"""All-or-nothing restore of a decoded, full host Data snapshot."""

from collections.abc import Mapping
from dataclasses import fields

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.io.checkpoint.state_archive import _model_digest as model_digest
from neuron_sim.types import Data, Model

OPERATOR = Operator(
    name="archive_restore_transaction",
    summary="All-or-nothing restore of a decoded, full host Data snapshot.",
    reference=(),
    kernel=(),
    static=(),
    host=("archive_restore_transaction",),
    device_entry=None,
    status="reference",
    internal=False,
)


def _identities(values):
    ids = np.asarray(values, dtype=object)
    if ids.ndim != 1 or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0
        for value in ids
    ):
        raise ValueError("identities must be a vector of nonnegative integers")
    result = list(map(int, ids))
    if len(set(result)) != len(result):
        raise ValueError("duplicate environment identity")
    return result


def _rows(nenv, env_ids, archive_ids, selected):
    targets = _identities(env_ids)
    sources = _identities(archive_ids)
    if len(targets) != nenv:
        raise ValueError("expected one identity per target environment")
    if selected is None:
        selected = np.ones(nenv, dtype=bool)
    mask = np.asarray(selected)
    if mask.shape != (nenv,) or mask.dtype.kind != "b":
        raise ValueError("selected must be a boolean vector in target order")
    lookup = {identity: row for row, identity in enumerate(sources)}
    dst = np.flatnonzero(mask)
    if any(targets[row] not in lookup for row in dst):
        raise ValueError("missing selected environment identity")
    src = np.array([lookup[targets[row]] for row in dst], dtype=np.intp)
    return len(sources), src, dst


def archive_restore_transaction(
    model: Model, current: Data, snapshot: Mapping[str, np.ndarray], *,
    archive_digest: str, env_ids, archive_ids, selected=None, history_fields=(),
) -> Data:
    """Return one new Data, without writing through either input or its views.

    archive_digest is the saved model_digest(model), including shared constants.
    snapshot contains raw host fields, not get_data exports. Each selected target
    identity must occur in archive_ids; archive order and batch size may differ.
    history_fields names required application history carried by current Data
    (e.g. a ring and its cursor), in addition to the complete loader layout.
    """
    if not isinstance(archive_digest, str) or model_digest(model) != archive_digest:
        raise ValueError("archive model mismatch")
    count, src, dst = _rows(current.nenv, env_ids, archive_ids, selected)
    names = tuple(field.name for field in fields(current) if field.name not in ("nenv", "dtype"))
    available = set(names)
    specs = layout.table(model)
    if not isinstance(snapshot, Mapping) or set(snapshot) != available or not specs.keys() <= available:
        raise ValueError("incomplete or unexpected snapshot or Data fields")
    if isinstance(history_fields, str):
        raise ValueError("expected a collection of history fields")
    history = tuple(history_fields)
    if any(not isinstance(name, str) or name not in available for name in history) or len(set(history)) != len(history):
        raise ValueError("missing or duplicate required history field")

    kinds = {"real": current.dtype, "int": np.dtype(np.int32), "bool": np.dtype(bool)}
    schema = {name: (layout.field_shapes(spec, model)[0], kinds[spec.kind]) for name, spec in specs.items()}
    for name, width in (("history", model.nhistory), ("userdata", model.nuserdata)):
        if width:
            if name not in names:
                raise ValueError(f"missing required {name}")
            schema[name] = ((width,), current.dtype)

    checked = {}
    for name in names:
        target = getattr(current, name)
        tail, dtype = schema.get(name, (target.shape[1:], target.dtype))
        if target.shape != (current.nenv, *tail) or target.dtype != dtype:
            raise ValueError(f"invalid target field: {name}")
        value = snapshot[name]
        if not isinstance(value, np.ndarray) or value.shape != (count, *tail) or value.dtype != dtype:
            raise ValueError(f"invalid archive field: {name}")
        checked[name] = np.asarray(value)

    candidate = {}
    for name, value in checked.items():
        if dst.size == current.nenv:
            candidate[name] = value[src]
        else:
            candidate[name] = np.array(getattr(current, name), copy=True)
            candidate[name][dst] = value[src]
    return current.replace(**candidate)
