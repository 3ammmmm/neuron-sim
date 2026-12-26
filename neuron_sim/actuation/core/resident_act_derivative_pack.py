"""Fuse actuator production and static activation-address packing in SBUF."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv
from neuron_sim.actuation.core.actuation import kernel as actuation
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.types import Binding, DisableBit, DynType

OPERATOR = Operator(
    name="resident_act_derivative_pack",
    summary="Actuator production with activation derivatives packed by static address in SBUF.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding("resident_act_derivative_pack", actuation.BINDING.reads, actuation.BINDING.writes)


class _DerivativeGroups:
    """Expose the producer's address-based row interface over compact dynamics tiles."""

    def __init__(self, cx, model):
        self.groups = []
        self.locations = {}
        for kind, owners in tables(model)["dyn"]:
            if kind == DynType.NONE:
                continue
            addresses = tuple(int(model.actuator_actadr[owner]) for owner in owners)
            tile = cx.temp(len(owners), 1)
            self.groups.append((addresses, tile))
            for row, address in enumerate(addresses):
                if model.actuator_actnum[owners[row]] != 1 or address in self.locations:
                    raise ValueError("expected one distinct activation address per stateful actuator")
                self.locations[address] = tile, row
        if self.locations.keys() != set(range(model.na)):
            raise ValueError("actuator activation addresses must cover [0, na)")

    def rows(self, start, length):
        tile, row = self.locations[start]
        return tile.rows(row, length)

    def pack(self, cx, destination):
        for addresses, tile in self.groups:
            conv.scatter_static(cx, destination, addresses, tile)
            cx.release(tile)


def emit(cx, model, constants=()):
    """Leave act_dot ready for either integrator, without a host round trip."""
    if not model.na or model.opt.disableflags & DisableBit.ACTUATION:
        actuation.emit(cx, model, constants)
        return
    destination = cx.fields["act_dot"]
    sources = _DerivativeGroups(cx, model)
    cx.fields["act_dot"] = sources
    actuation.emit(cx, model, constants)
    cx.fields["act_dot"] = destination
    sources.pack(cx, destination)


def _build(model, group):
    cx = conv.Context(group)
    sizes = dict(ctrl=(model.nu,), act=(model.na,), actuator_length=(model.nout,),
                 actuator_velocity=(model.nout,), actuator_moment=(model.nout, model.nv),
                 qfrc_gravcomp=(model.nv,), act_dot=(model.na,), actuator_force=(model.nout,),
                 qfrc_actuator=(model.nv,))
    enabled = model.nactuator and not model.opt.disableflags & DisableBit.ACTUATION
    reads = BINDING.reads[:-1] if enabled else ("act_dot",)
    inputs = tuple(name for name in reads if all(sizes[name]))
    outputs = tuple(name for name in BINDING.writes if all(sizes[name]))
    for name in dict.fromkeys(inputs + outputs):
        rows, *width = sizes[name]
        cx.fields[name] = cx.temp(rows, width[0] if width else 1)
    emit(cx, model)
    if not outputs:
        outputs = ("_empty",)
        marker = cx.fields["_empty"] = cx.temp(1, 1)
        cx.issue("fill", marker, marker, 0.)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f"{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}")
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    input_shapes = tuple((128, group, *sizes[name]) for name in inputs)
    cx.instructions["DMA"] += len(inputs) + len(outputs)

    @nki.jit
    def pack_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None):
        arguments = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=arguments[index].reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        results = []
        for slot in destinations:
            shape = shapes[slot][:3]
            result = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot].reshape(shape))
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                       pack_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
