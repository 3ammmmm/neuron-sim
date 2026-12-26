"""Device-side history claims, selective restore and resident fiber response."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout import tile_shape
from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.material.mpm_fiber_stress import kernel as stress
from neuron_sim.mpm.core.mpm_batch_state.kernel import _BatchKernel
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch.static import BINDING, FIELDS, HISTORY, group_materials

_KEYS = ('env_id', 'particle_id', 'particle_valid', 'group_id')
_STATE = batch.STATE + HISTORY


def migration_inputs(target, source):
    """Target carries runtime initial values and any explicit input overrides."""
    names = _KEYS + _STATE + tuple(name for name in batch.READ_ONLY if name not in _KEYS)
    old = {'old_' + name: getattr(source, name) for name in names}
    return SimpleNamespace(**vars(target), replace=target.replace, **old)


def migrate(model, source, target, *, inherit=(), G=1, aligned=False):
    """Scan all environment candidates unless the caller guarantees row alignment."""
    if source.nenv != target.nenv:
        raise ValueError('source and target batch sizes differ')
    kernel = build(model, G, mode='migrate', inherit=inherit)
    result = target
    for candidate in range(1 if aligned else source.nenv):
        ports = migration_inputs(result, source)
        if not aligned:
            rows = [candidate] * source.nenv
            for name in kernel.input_names:
                if name.startswith('old_'):
                    setattr(ports, name, getattr(ports, name)[rows])
        result = kernel.simulate(ports)
    for name in inherit:
        getattr(result, name).flags.writeable = False
    return result


def reset_inputs(data, mask, initial):
    """Commit an initialized or migrated snapshot in destination slot order."""
    if not isinstance(mask, np.ndarray) or mask.shape != (data.nenv,) or mask.dtype != bool:
        raise ValueError('expected a boolean mask of shape (nenv,)')
    ports = {'initial_' + name: getattr(initial, name) for name in _STATE}
    return SimpleNamespace(**vars(data), replace=data.replace, mask=mask, **ports)


def _extra(cx, op, dst, src, arg):
    cx.ops.append((op, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    cx.instructions['Vector'] += 1


def _claim(cx, enabled, current, old):
    mismatch = cx.temp(*current.shape, nl.int32)
    _extra(cx, 'xor', mismatch, current, old)
    match = cx.binary('copy', enabled)
    zero = cx.binary('fill', match, 0.)
    cx.issue('copy_if', match, zero, mismatch)
    cx.release(zero)
    cx.release(mismatch)
    return match


def _write(cx, dst, src, mask):
    if dst.shape == mask.shape:
        cx.issue('copy_if', dst, src, mask)
    else:
        expanded = cx.temp(*dst.shape, nl.int32)
        _extra(cx, 'broadcast', expanded, mask, dst.shape)
        cx.issue('copy_if', dst, src, expanded)
        cx.release(expanded)


def _migrate(cx, inherit):
    fields = cx.fields
    one = cx.binary('fill', fields['env_id'], 1.)
    same_env = _claim(cx, one, fields['env_id'], fields['old_env_id'])
    cx.release(one)
    particle = list(batch.STATE)
    for name in inherit:
        if batch.AXES[name][0] == 'particle':
            particle.append(name)
        elif name in fields:
            _write(cx, fields[name], fields['old_' + name], same_env)
    if 'particle_id' not in fields:
        cx.release(same_env)
        return
    count = fields['particle_id'].shape[0]
    groups = fields['group_id'].shape[1] if 'group_id' in fields else 0
    for dest in range(count):
        active = cx.binary('mul', same_env, fields['particle_valid'].rows(dest, 1))
        for source in range(count):
            enabled = cx.binary('mul', active, fields['old_particle_valid'].rows(source, 1))
            match = _claim(cx, enabled, fields['particle_id'].rows(dest, 1), fields['old_particle_id'].rows(source, 1))
            cx.release(enabled)
            for name in particle:
                _write(cx, fields[name].rows(dest, 1), fields['old_' + name].rows(source, 1), match)
            for group in range(groups):
                key = fields['group_id'].rows(dest, 1).cols(group)
                live = cx.binary('ge', key, 0)
                cx.issue('mul', live, live, match)
                for previous in range(groups):
                    old_key = fields['old_group_id'].rows(source, 1).cols(previous)
                    owned = _claim(cx, live, key, old_key)
                    for name in HISTORY:
                        width = fields[name].shape[1] // groups
                        dst = fields[name].rows(dest, 1).cols(group * width, width)
                        src = fields['old_' + name].rows(source, 1).cols(previous * width, width)
                        _write(cx, dst, src, owned)
                    cx.release(owned)
                cx.release(live)
            cx.release(match)
        cx.release(active)
    cx.release(same_env)


def _reset(cx):
    for name in _STATE + batch.SCRATCH:
        if name not in cx.fields:
            continue
        dst = cx.fields[name]
        if name in _STATE:
            _write(cx, dst, cx.fields['initial_' + name], cx.fields['mask'])
        else:
            zero = cx.temp(*dst.shape, cx.dtypes[dst.slot])
            cx.issue('fill', zero, zero, 0)
            _write(cx, dst, zero, cx.fields['mask'])
            cx.release(zero)


def emit(cx, model, constants=()):
    """Bind the fiber stress directly to the restored F, directions and activation."""
    groups, materials = group_materials(model, np.float32)
    fields = cx.fields
    if 'particle_valid' not in fields:
        grid = fields['grid_force']
        cx.issue('fill', grid, grid, 0.)
        return
    rows = fields['particle_valid'].shape[0]
    local = dict(fields, first_piola=fields['piola'], kirchhoff=fields['tau'], valid=fields['material_valid'])
    local['fiber_piola'] = cx.temp(rows, 9)
    if not groups:
        for name, width in [('reference_direction', 3), ('current_direction', 3), ('stretch', 1), ('fiber_energy', 1)]:
            local[name] = cx.temp(rows, width)
        cx.issue('fill', local['reference_direction'], local['reference_direction'], 0.)
    if 'node_index' not in fields:
        for name, width, dtype in [('node_index', 1, nl.int32), ('neighbor_valid', 1, nl.int32),
                                   ('weight_gradient', 3, nl.float32), ('slot_force', 3, nl.float32)]:
            local[name] = cx.temp(rows, width, dtype)
            cx.issue('fill', local[name], local[name], 0)
    threshold = local['stretch_threshold'] = cx.temp(rows, max(groups, 1))
    stiffness = local['stiffness'] = cx.temp(rows, max(groups, 1))
    cx.issue('fill', threshold, threshold, 1.)
    cx.issue('fill', stiffness, stiffness, 0.)
    if groups:
        slots = fields['material_slot']
        for index, material in enumerate(materials):
            selected = cx.temp(rows, groups)
            _extra(cx, 'slot', selected, slots, index)
            limit = cx.binary('fill', threshold, float(material[4]))
            modulus = cx.binary('scale', fields['activation'], float(material[5]))
            cx.issue('copy_if', threshold, limit, selected)
            cx.issue('copy_if', stiffness, modulus, selected)
            for tile in (limit, modulus, selected):
                cx.release(tile)
        live = cx.binary('ge', fields['group_id'], 0)
        axis = local['reference_direction'] = cx.temp(rows, groups * 3)
        cx.issue('fill', axis, axis, 0.)
        for group in range(groups):
            start = group * 3
            _write(cx, axis.cols(start, 3), fields['reference_direction'].cols(start, 3), live.cols(group))
        cx.issue('mul', stiffness, stiffness, live)
    cx.fields = local
    stress.emit(cx)
    cx.fields = fields
    if groups:
        cx.issue('mul', fields['stretch'], fields['stretch'], live)
        for group in range(groups):
            start = group * 3
            current = fields['current_direction'].cols(start, 3)
            masked = stress._masked(cx, current, live.cols(group))
            cx.issue('copy', current, masked)
            cx.release(masked)
        cx.release(live)
    for tile in local.values():
        if tile not in fields.values():
            cx.release(tile)


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op == 'xor':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif op == 'slot':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'broadcast':
            rows, width = right
            src = _conv._view(slots, left)
            if rows > 1 and src.shape[2] == 1:
                src = src.broadcast(2, rows)
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=src.broadcast(3, width), engine=nisa.vector_engine)
        else:
            stress.execute_ops(slots, (instruction,))


def build(m, G=1, *, mode='response', inherit=()):
    """Migrate onto caller seeds, reset selected rows, or run the shared binding."""
    inherit = tuple(dict.fromkeys(inherit))
    if mode not in ('response', 'migrate', 'reset') or (inherit and mode != 'migrate'):
        raise ValueError('invalid fiber launch mode')
    if set(inherit) - (set(batch.READ_ONLY) - {'particle_valid'}):
        raise ValueError('only non-topological inputs can be inherited')
    return m.cache((__name__, G, mode, inherit), lambda: _build(m, G, mode, inherit))


def _build(model, groups, mode, inherit):
    cx = _conv.Context(groups)
    kinds = {'real': np.float32, 'int': np.int32, 'bool': np.bool_}
    layout = {spec.name: (tile_shape(spec, model, groups)[2:], kinds[spec.kind]) for spec in FIELDS}
    reads, writes = BINDING.reads, BINDING.writes
    if mode == 'migrate':
        seeds = _KEYS + _STATE + inherit
        reads = seeds + tuple('old_' + name for name in seeds)
        writes = _STATE + inherit + batch.SCRATCH
        for name in seeds:
            layout['old_' + name] = layout[name]
    elif mode == 'reset':
        layout['mask'] = ((), np.bool_)
        writes = _STATE + batch.SCRATCH
        reads = ('mask',) + writes + tuple('initial_' + name for name in _STATE)
        for name in _STATE:
            layout['initial_' + name] = layout[name]
    inputs = tuple(name for name in reads if prod(layout[name][0]))
    outputs = tuple(name for name in writes if prod(layout[name][0]))
    for name in dict.fromkeys(inputs + outputs):
        shape, dtype = layout[name]
        rows, width = (shape[0], prod(shape[1:])) if shape else (1, 1)
        cx.fields[name] = cx.temp(rows, width, nl.float32 if dtype == np.float32 else nl.int32)
    if mode == 'response':
        emit(cx, model)
    elif mode == 'reset':
        _reset(cx)
    else:
        _migrate(cx, inherit)
        for name in batch.SCRATCH:
            if name in cx.fields:
                cx.issue('fill', cx.fields[name], cx.fields[name], 0)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    results = tuple(cx.fields[name].slot for name in outputs)
    in_shapes = tuple((128, groups, *layout[name][0]) for name in inputs)
    out_shapes = tuple((128, groups, *layout[name][0]) for name in outputs)
    count = len(inputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None,
               arg32=None, arg33=None, arg34=None, arg35=None, arg36=None, arg37=None, arg38=None, arg39=None,
               arg40=None, arg41=None, arg42=None, arg43=None, arg44=None, arg45=None, arg46=None, arg47=None,
               arg48=None, arg49=None, arg50=None, arg51=None, arg52=None, arg53=None, arg54=None, arg55=None,
               arg56=None, arg57=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                   arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26,
                   arg27, arg28, arg29, arg30, arg31, arg32, arg33, arg34, arg35, arg36, arg37, arg38, arg39,
                   arg40, arg41, arg42, arg43, arg44, arg45, arg46, arg47, arg48, arg49, arg50, arg51, arg52,
                   arg53, arg54, arg55, arg56, arg57)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=sources[index].reshape(shapes[index]))
        _execute(slots, ops)
        returned = []
        for port, index in enumerate(results):
            out = nl.ndarray(out_shapes[port], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index].reshape(out_shapes[port]))
            returned.append(out)
        return tuple(returned)

    dtypes = tuple(np.float32 if layout[name][1] == np.float32 else np.int32 for name in inputs)
    kernel = _BatchKernel(BINDING.segment, reads, writes, groups, cx.instructions, cx.peak,
                          kernel, in_shapes, dtypes, inputs, outputs)
    kernel.layout = layout
    return kernel
