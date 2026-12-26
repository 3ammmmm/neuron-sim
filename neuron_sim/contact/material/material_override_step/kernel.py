"""Route committed material records to geometry tables for the current frame."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.material.material_override_step.static import BINDING, TABLES
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import make_data_class

_WIDTH = dict(zip(TABLES, (3, 2, 5, 2), strict=True))
_INPUTS = (*BINDING.reads, 'geom_source', 'group', 'has_slot', *('base_' + name for name in TABLES))
_Data = make_data_class(dict.fromkeys(_INPUTS + BINDING.writes))


def _lower(slots, ops):
    for op, dest, left, right in ops:
        if op == 'xor_ids':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif op == 'is_zero':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _matches(cx, other):
    diff = cx.temp(1, 1, nl.int32)
    cx.ops.append(('xor_ids', diff.ref(), cx.fields['env_ids'].ref(), other.ref()))
    same = cx.temp(1, 1)
    cx.ops.append(('is_zero', same.ref(), diff.ref(), None))
    cx.instructions['Vector'] += 2
    cx.release(diff)
    return same


def emit(cx):
    """Borrow packed fields, writing the installed values into the baseline tiles."""
    fields = cx.fields
    source = fields['geom_source']
    managed = cx.binary('ge', source, 0)
    group, *values = gather.emit(cx, managed, source, fields['group'],
                                 *(fields['source_' + name] for name in TABLES[:-1]))
    chosen, bounce = gather.emit(cx, managed, group, fields['slot_selected'], fields['slot_material'])
    slots = cx.temp(*source.shape, nl.int32)
    cx.issue('fill', slots, slots, -1)
    cx.issue('copy_if', slots, group, managed)
    keep = cx.binary('lt', fields['restore'], 1)
    live = cx.binary('mul_rows', managed, keep)
    apply = _matches(cx, fields['source_env_ids'])
    cx.issue('mul', apply, apply, fields['applied'])
    selected = cx.temp(*source.shape, nl.int32)
    cx.issue('mul_rows', selected, live, apply)
    cx.issue('mul', selected, selected, chosen)
    retained = cx.binary('sub', live, selected)
    aligned = _matches(cx, fields['current_env_ids'])
    cx.issue('mul_rows', retained, retained, aligned)
    for tile in (managed, group, chosen, keep, live, apply, aligned):
        cx.release(tile)
    outputs = [fields['env_ids'], source, slots, selected, fields['restore']]
    for name, value in zip(TABLES, (*values, bounce), strict=True):
        dest = fields['base_' + name]
        update = cx.binary('mul_rows', selected, fields['has_slot']) if name == 'geom_material' else selected
        for col in range(dest.shape[1]):
            cx.issue('copy_if', dest.cols(col), fields[name].cols(col), retained)
            cx.issue('copy_if', dest.cols(col), value.cols(col), update)
        outputs.append(dest)
        cx.release(value)
        if update is not selected:
            cx.release(update)
    cx.release(retained)
    return tuple(outputs)


def build(model, G=1, *, nsource=None, nslot=None):
    """Fix capacities only; both geometry and material maps are runtime inputs."""
    sources = model.ngeom if nsource is None else nsource
    slots = model.ngeom if nslot is None else nslot
    if min(sources, slots, model.ngeom) < 1:
        raise ValueError('expected positive geometry and slot capacities')
    if hasattr(model, 'cache'):
        return model.cache((__name__, G, sources, slots), lambda: _build(model, G, sources, slots))
    return _build(model, G, sources, slots)


def _build(model, G, sources, slots):
    cx = _conv.Context(G)
    rows = dict(group=sources, geom_source=model.ngeom, slot_selected=slots)
    for name in _INPUTS:
        if name == 'slot_material':
            tile = cx.temp(slots, 2)
        elif name.startswith('source_geom_'):
            tile = cx.temp(sources, _WIDTH[name[7:]])
        elif name.removeprefix('base_') in TABLES:
            tile = cx.temp(model.ngeom, _WIDTH[name.removeprefix('base_')])
        else:
            tile = cx.temp(rows.get(name, 1), 1, nl.int32)
        cx.fields[name] = tile
    targets = tuple(tile.slot for tile in emit(cx))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(_INPUTS)
    cx.instructions['DMA'] = count + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('material override exceeds SBUF capacity')

    @nki.jit
    def kernel(env_ids, source_env_ids, current_env_ids, applied, slot_selected, restore, slot_material,
               source_geom_friction, source_geom_solref, source_geom_solimp, geom_friction, geom_solref,
               geom_solimp, geom_material, geom_source, group, has_slot, base_geom_friction, base_geom_solref,
               base_geom_solimp, base_geom_material):
        args = (env_ids, source_env_ids, current_env_ids, applied, slot_selected, restore, slot_material,
                source_geom_friction, source_geom_solref, source_geom_solimp, geom_friction, geom_solref,
                geom_solimp, geom_material, geom_source, group, has_slot, base_geom_friction, base_geom_solref,
                base_geom_solimp, base_geom_material)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        gather.execute_ops(tiles, ops, _lower)
        results = tuple(nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=results[index], src=tiles[slot])
        return results

    program = _Program(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:count], tuple(np.dtype(kind) for kind in types[:count]), _INPUTS, BINDING.writes)
    program.model, program.sources, program.slots = model, sources, slots
    return program


def _ids(value):
    ids = np.asarray(value)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or (ids < 0).any() or (ids > 0xffffffff).any()
            or np.unique(ids).size != ids.size):
        raise ValueError('expected unique uint32 environment identities')
    return ids.astype(np.uint32, copy=False)


def _order(ids, target):
    order = ids.argsort()
    index = np.searchsorted(ids[order], target)
    if (index == ids.size).any() or not np.array_equal(ids[order[index]], target):
        raise ValueError('missing environment identity')
    return order[index]


def _checked(value, shape, dtype):
    array = np.asarray(value)
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f'expected {dtype} array of shape {shape}')
    return array


def _pad(value, capacity):
    if value.shape[1] == capacity:
        return value
    result = np.zeros((len(value), capacity, *value.shape[2:]), value.dtype)
    result[:, :value.shape[1]] = value
    return result


class _Program(_conv.Kernel):
    def run(self, record, **inputs):
        output = self.simulate(self.bind(record, **inputs))
        return {name: getattr(output, name) for name in self.writes}

    def bind(self, record, *, env_ids, geom_source, group, geom_material, slot_material=None,
             slot_selected=None, current=None, restore=None):
        ids, original = _ids(env_ids), _ids(record['env_ids'])
        rows = _order(original, ids)
        old = ids if current is None else _ids(current['env_ids'])
        previous = _order(old, ids)
        size, count, geoms = len(ids), len(original), self.model.ngeom
        offsets = record['material_offset']
        if offsets.ndim != 3 or offsets.shape[::2] != (count, 10):
            raise ValueError('invalid material slot layout')
        slots = offsets.shape[1]
        source, group = np.asarray(geom_source), np.asarray(group)
        if (group.ndim != 1 or group.dtype.kind not in 'iu' or len(group) > self.sources or slots > self.slots
                or (group < 0).any() or (group >= slots).any() or source.shape != (geoms,)
                or source.dtype.kind not in 'iu' or (source < -1).any() or (source >= len(group)).any()):
            raise ValueError('invalid geometry or slot mapping/capacity')
        if restore is None:
            restore = np.zeros(size, bool)
        if slot_selected is None:
            slot_selected = np.ones((count, slots), bool)
        present = slot_material is not None
        if not present:
            slot_material = np.zeros((count, slots, 2), np.float32)
        shape = (size, geoms)
        fields = dict(env_ids=ids, source_env_ids=original[rows], current_env_ids=old[previous],
                      applied=_checked(record['applied'], (count,), bool)[rows],
                      restore=_checked(restore, (size,), bool), has_slot=np.full(size, present),
                      slot_selected=_pad(_checked(slot_selected, (count, slots), bool)[rows], self.slots),
                      slot_material=_pad(_checked(slot_material, (count, slots, 2), np.float32)[rows], self.slots),
                      group=_pad(np.broadcast_to(group, (size, len(group))), self.sources),
                      geom_source=np.broadcast_to(source.astype(np.int32), shape),
                      material_slot=np.empty(shape, np.int32), selected=np.empty(shape, bool))
        for name, width in _WIDTH.items():
            if name != 'geom_material':
                values = _checked(record[name], (count, len(group), width), np.float32)
                fields['source_' + name] = _pad(values[rows], self.sources)
            base = geom_material if name == 'geom_material' else getattr(self.model, name)
            base = _checked(np.asarray(base, np.float32), (geoms, width), np.float32)
            fields['base_' + name] = np.broadcast_to(base, (*shape, width))
            fields[name] = (fields['base_' + name] if current is None else
                            _checked(current[name], (len(old), geoms, width), np.float32)[previous])
        return _Data(size, np.float32, **fields)


def run(model, record, *, G=1, **inputs):
    program = build(model, G, nsource=max(1, len(inputs['group'])), nslot=max(1, record['material_offset'].shape[1]))
    return program.run(record, **inputs)
