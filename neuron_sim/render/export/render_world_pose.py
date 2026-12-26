"""Gather current world-space positions and local-to-world matrices for a receiver."""

from dataclasses import dataclass
from operator import index

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.export.render_pose import RenderPose
from neuron_sim.types import Binding
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_world_pose",
    summary="Gather current world positions and local-to-world matrices of selected bodies, geoms and cameras.",
    reference=(),
    kernel=("build", "BINDING", "Selection", "PoseKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

_FIELDS = ("xpos", "xmat", "geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat")
BINDING = Binding("render_world_pose", _FIELDS, _FIELDS)


@dataclass(frozen=True)
class Selection:
    ids: tuple[int, ...]
    mask: tuple[bool, ...]
    names: tuple[str, ...]


@dataclass(kw_only=True)
class PoseKernel(_conv.Kernel):
    body: Selection
    geom: Selection
    cam: Selection

    def simulate(self, data) -> RenderPose:
        """Return a retained frame, not a replacement for the simulation state."""
        if data.dtype != np.float32:
            raise TypeError("kernel simulation requires float32 Data")
        groups = (self.body, self.geom, self.cam)
        arrays = {}
        for num, name in enumerate(self.writes):
            tail = (3, 3) if name.endswith("xmat") else (3,)
            arrays[name] = np.empty((data.nenv, len(groups[num // 2].ids), *tail), np.float32)
        if self.output_names:
            batch = 128 * self.G
            for num, args in enumerate(self.batches(data)):
                outputs = self.simulate_batch(*args)
                for name, result in zip(self.output_names, outputs, strict=True):
                    rows = arrays[name][num * batch:(num + 1) * batch]
                    rows[:] = result.reshape(batch, *rows.shape[1:])[:len(rows)]
        return RenderPose(self.body.names, self.geom.names, self.cam.names, **arrays)


def emit(cx, selections):
    """Copy contiguous ID runs in SBUF, retaining duplicate and masked slots."""
    outputs = {}
    for num, name in enumerate(_FIELDS):
        ids = selections[num // 2].ids
        if not ids:
            continue
        if -1 not in ids:
            outputs[name] = _conv.gather_static(cx, cx.fields[name], ids)
            continue
        dst = outputs[name] = cx.temp(len(ids), 9 if name.endswith("xmat") else 3)
        for slot, obj in enumerate(ids):
            row = dst.rows(slot, 1)
            if obj == -1:
                cx.issue("fill", row, row, 0)
            else:
                cx.issue("copy", row, cx.fields[name].rows(obj, 1))
    return outputs


def _build(model, group, ids):
    cx = _conv.Context(group)
    names = model.names.tobytes()

    def label(start):
        return names[start:names.index(b"\0", start)].decode()

    selections = []
    for kind, selected in zip(("body", "geom", "cam"), ids, strict=True):
        offsets = getattr(model, f"name_{kind}adr")
        labels = tuple(label(offsets[obj]) if obj >= 0 else "" for obj in selected)
        selections.append(Selection(selected, tuple(obj >= 0 for obj in selected), labels))
    for num, name in enumerate(_FIELDS):
        kind = num // 2
        if any(selections[kind].mask):
            count = (model.nbody, model.ngeom, model.ncam)[kind]
            cx.fields[name] = cx.temp(count, 9 if name.endswith("xmat") else 3)
    outputs = emit(cx, selections)
    targets = tuple(tile.slot for tile in outputs.values())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    count = len(cx.fields)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None):
        inputs = (arg0, arg1, arg2, arg3, arg4, arg5)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for num in range(count):
            nisa.dma_copy(dst=slots[num], src=inputs[num])
        _conv.execute_ops(slots, ops)
        results = tuple(nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm) for slot in targets)
        for num, slot in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=slots[slot])
        return results

    cx.instructions["DMA"] = count + len(targets)
    return PoseKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:count], input_names=tuple(cx.fields), output_names=tuple(outputs),
                      body=selections[0], geom=selections[1], cam=selections[2])


def build(m, G=1, *, body_ids=None, geom_ids=None, cam_ids=None) -> PoseKernel:
    """None selects model order; -1 reserves a zero-filled slot with mask False."""
    groups = []
    for requested, size in ((body_ids, m.nbody), (geom_ids, m.ngeom), (cam_ids, m.ncam)):
        selected = tuple(range(size)) if requested is None else tuple(map(index, requested))
        if any(obj < -1 or obj >= size for obj in selected):
            raise IndexError(f"object ID outside [-1, {size})")
        groups.append(selected)
    ids = tuple(groups)
    return m.cache((__name__, G, ids), lambda: _build(m, G, ids))
