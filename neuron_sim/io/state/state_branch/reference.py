"""Snapshot-based branching within one batch of host Data."""

import numpy as np

from neuron_sim.types import Data


def _ids(values, nenv):
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("environment IDs must be one-dimensional integer sequences")
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError("boolean IDs are not allowed")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("environment ID outside batch")
    return ids.astype(np.intp, copy=False)


def state_branch(data: Data, src_ids, dst_ids, fields, *, history_fields=(), history="copy") -> Data:
    """Return a new batch, mapping src_ids to unique dst_ids in request order.

    The disjoint name collections fields and history_fields select Data arrays.
    Regular fields always follow the mapping. History arrays (e.g. ring, cursor,
    length) follow it in 'copy' mode or retain destination values in 'preserve'
    mode. All named arrays become private writable copies, even read-only
    broadcasts. Unlisted fields remain shared, as in Data.replace.
    Empty mappings and self-copies are valid. The input is never written.
    """
    src = _ids(src_ids, data.nenv)
    dst = _ids(dst_ids, data.nenv)
    if src.size != dst.size or np.unique(dst).size != dst.size:
        raise ValueError("each source requires one distinct destination")
    if history not in ("copy", "preserve"):
        raise ValueError("history must be 'copy' or 'preserve'")
    if isinstance(fields, str) or isinstance(history_fields, str):
        raise ValueError("pass collections of field names")
    regular = tuple(fields)
    names = regular + tuple(history_fields)
    for name in names:
        if not isinstance(name, str) or not isinstance(vars(data).get(name), np.ndarray):
            raise ValueError(f"unknown Data field: {name!r}")
    if len(set(names)) != len(names):
        raise ValueError("field names must be distinct across both collections")

    arrays = {name: getattr(data, name).copy() for name in names}
    for name in names if history == "copy" else regular:
        arrays[name][dst] = getattr(data, name)[src]
    return data.replace(**arrays)
