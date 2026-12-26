"""Runtime generalized-force queries over full environment-local DOF tables."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

SOURCES = ("qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator", "qfrc_constraint")
BINDING = Binding("view_force_budget", (*SOURCES, "inertia", "dof_ids", "source_mask", "valid"),
                  ("terms", "selected", "unselected", "residual"))


class ForceBudget(NamedTuple):
    terms: np.ndarray
    available: np.ndarray
    selected: np.ndarray
    unselected: np.ndarray
    residual: np.ndarray


def emit(cx, tables, ids, mask, valid):
    """Emit one gather per table and group, vectorized over all request slots."""
    safe = cx.temp(*ids.shape, nl.int32)
    cx.issue("fill", safe, safe, 0)
    cx.issue("copy_if", safe, ids, valid)
    terms = cx.temp(*mask.shape)
    selected, unselected, balance, zero = (cx.temp(*ids.shape) for _ in range(4))
    for tile in (selected, unselected, balance, zero):
        cx.issue("fill", tile, tile, 0.)
    raw = cx.temp(*ids.shape)
    for index, table in enumerate(tables):
        cx.ops.append(("gather", raw.ref(), table.ref(), safe.ref()))
        cx.instructions["GpSimd"] += cx.G
        if index == SOURCES.index("qfrc_bias"):
            cx.issue("neg", raw, raw)
        value = cx.select(valid, raw, 0.)
        if index == len(SOURCES):
            cx.issue("sub", balance, balance, value)
        else:
            cx.issue("copy", terms.cols(index), value)
            cx.issue("add", balance, balance, value)
            chosen = mask.cols(index)
            for target, part in ((selected, cx.select(chosen, value, zero)),
                                 (unselected, cx.select(chosen, zero, value))):
                cx.issue("add", target, target, part)
                cx.release(part)
        cx.release(value)
    for tile in (safe, raw, zero):
        cx.release(tile)
    return terms, selected, unselected, balance


def _execute(slots, ops, groups):
    for op, dest, left, right in ops:
        if op == "gather":
            for group in range(groups):
                nisa.nc_n_gather(dst=_conv._view(slots, dest)[:, group, :, 0],
                                 data=_conv._view(slots, left)[:, group, :, 0],
                                 indices=_conv._view(slots, right)[:, group, :, 0].view(nl.uint32))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(m=None, G=1, *, nv=None, count=None):
    """Specialize only table and request extents, never IDs or mask values."""
    if m is not None:
        return m.cache((__name__, G, count), lambda: build(G=G, nv=m.nv, count=count))
    count = nv if count is None else count
    if nv is None or nv < 1 or count < 1:
        raise ValueError("physical nv and count must be positive")
    cx = _conv.Context(G)
    tables = tuple(cx.temp(nv, 1) for _ in range(len(SOURCES) + 1))
    ids, mask, valid = (cx.temp(count, width, nl.int32) for width in (1, len(SOURCES), 1))
    outputs = tuple(tile.slot for tile in emit(cx, tables, ids, mask, valid))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions["DMA"] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(passive, bias, applied, actuator, constraint, inertia, dof_ids, source_mask, valid):
        args = (passive, bias, applied, actuator, constraint, inertia, dof_ids, source_mask, valid)
        slots = [nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx in range(len(args)):
            nisa.dma_copy(dst=slots[idx], src=args[idx])
        _execute(slots, ops, G)
        arrays = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtype=types[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            arrays.append(out)
        return tuple(arrays)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * len(tables) + (np.int32,) * 3)


def _run(data, dof_ids, source_mask, inertia, valid, launch):
    inertia = np.asarray(inertia)
    if data.dtype != np.float32:
        raise TypeError("force budget kernel requires float32 Data")
    if inertia.ndim != 2 or inertia.shape[0] != data.nenv or inertia.dtype != data.dtype:
        raise ValueError("inertia must match Data dtype and shape (nenv, nv)")
    nenv, nv = inertia.shape
    valid = np.ones(nenv, bool) if valid is None else np.asarray(valid)
    if valid.dtype != np.bool_ or valid.shape != (nenv,):
        raise ValueError("expected boolean valid vector")
    ids = np.asarray(dof_ids)
    if ids.ndim == 1:
        ids = np.broadcast_to(ids, (nenv, ids.size))
    if ids.ndim != 2 or ids.shape[0] != nenv or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("expected integer dof_ids")
    if any(not 0 <= int(dof) < nv for row, active in zip(ids, valid, strict=True) if active for dof in row):
        raise IndexError("dof_ids out of range")
    shape = (*ids.shape, len(SOURCES))
    mask = np.asarray(source_mask)
    if mask.dtype != np.bool_ or mask.shape not in ((len(SOURCES),), (nenv, len(SOURCES)), shape):
        raise ValueError("expected boolean source_mask in SOURCES order")
    if mask.ndim == 2:
        mask = mask[:, None, :]
    fields = {name: getattr(data, name, None) for name in SOURCES}
    available = np.array([field is not None for field in fields.values()])
    for name, field in fields.items():
        if field is not None and (field.shape != inertia.shape or field.dtype != data.dtype):
            raise ValueError(f"{name} must match inertia shape and dtype")
    if not ids.size:
        return ForceBudget(np.empty(shape, data.dtype), available, *(np.empty(ids.shape, data.dtype) for _ in range(3)))
    if not nv:
        inertia = np.zeros((nenv, 1), data.dtype)
    for name, field in fields.items():
        if field is None or not nv:
            fields[name] = np.zeros_like(inertia)
    inputs = SimpleNamespace(nenv=nenv, **fields, inertia=inertia, dof_ids=ids,
                             source_mask=np.broadcast_to(mask, shape), valid=np.broadcast_to(valid[:, None], ids.shape))
    kernel = build(nv=inertia.shape[1], count=ids.shape[1])
    batches = [launch(kernel, *args) for args in kernel.batches(inputs)]
    terms, *sums = (np.concatenate(parts, axis=0)[:nenv, 0] for parts in zip(*batches, strict=True))
    return ForceBudget(terms, available, *(array[..., 0] for array in sums))


def view_force_budget(data, dof_ids, source_mask, inertia, *, valid=None):
    """Run the float32 NKI simulator on complete force tables, retaining duplicate slots."""
    return _run(data, dof_ids, source_mask, inertia, valid, _conv.Kernel.simulate_batch)
