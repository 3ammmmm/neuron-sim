"""Model-local MPM state exchange, masked initialization and velocity promotion."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout import tile_shape
from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.mpm.core.mpm_batch_state import static as schema
from neuron_sim.mpm.core.mpm_batch_state.static import BINDING

_SPECS = {spec.name: spec for spec in schema.FIELDS}


def reset_inputs(data, mask, initial=None):
    """Attach auxiliary launch ports without adding them to the shared Data schema."""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (data.nenv,):
        raise ValueError('expected a boolean mask of shape (nenv,)')
    ports = {} if initial is None else {'initial_' + name: getattr(initial, name) for name in schema.STATE}
    return SimpleNamespace(**vars(data), mask=mask, replace=data.replace, **ports)


def affine_inputs(data, velocity_new, affine_new):
    """Keep the old affine matrix live for inactive particles until device selection."""
    staged = data.replace(particle_velocity_new=velocity_new)
    return SimpleNamespace(**vars(staged), affine_new=affine_new, replace=staged.replace)


class _BatchKernel(Kernel):
    def batches(self, data):
        for name, (shape, dtype) in self.layout.items():
            value = getattr(data, name)
            if value.shape != (data.nenv, *shape) or value.dtype != dtype:
                raise ValueError(f'incompatible MPM layout for {name}')
        yield from super().batches(data)


def emit(cx, model, constants=None, *, mode='exchange'):
    """Update resident state in place. Scratch is input only for local reset and promotion."""
    if mode in ('commit', 'affine', 'quadratic') and 'particle_velocity' in cx.fields:
        active = cx.fields['particle_valid']
        if mode == 'quadratic':
            mass = cx.fields['particle_mass']
            zero = cx.temp(*mass.shape)
            cx.issue('fill', zero, zero, 0.)
            positive = cx.binary('greater', mass, zero)
            cx.release(zero)
            active = cx.select(active, positive, 0.)
            cx.release(positive)
        for name in ('particle_velocity', 'affine') if mode == 'affine' else ('particle_velocity',):
            target = cx.fields[name]
            source = cx.fields[name + '_new']
            for column in range(target.shape[1]):
                cx.issue('copy_if', target.cols(column), source.cols(column), active)
        if mode == 'quadratic':
            cx.release(active)
    for name in BINDING.writes:
        if name not in cx.fields:
            continue
        target = cx.fields[name]
        if mode not in ('reset', 'restore'):
            if name in schema.SCRATCH:
                cx.issue('fill', target, target, 0)
            continue
        restore = mode == 'restore' and name in schema.STATE
        if restore:
            source = cx.fields['initial_' + name]
        else:
            source = cx.temp(*target.shape, cx.dtypes[target.slot])
            cx.issue('fill', source, source, _SPECS[name].zero)
            if name == 'deformation_gradient':
                for column in (0, 4, 8):
                    cx.issue('fill', source.cols(column), source.cols(column), 1.)
        cx.issue('copy_if', target, source, constants[target.shape])
        if not restore:
            cx.release(source)


def build(m, G=1, *, mode='exchange'):
    """Exchange committed history, or build an auxiliary reset/restore or commit launch."""
    if mode not in ('exchange', 'reset', 'restore', 'commit', 'affine', 'quadratic'):
        raise ValueError('unknown MPM exchange mode')
    return m.cache((__name__, G, mode), lambda: _build(m, G, mode))


def _build(model, groups, mode):
    cx = Context(groups)
    kinds = {'real': np.float32, 'int': np.int32, 'bool': np.bool_}
    layout = {name: (tile_shape(spec, model, groups)[2:], kinds[spec.kind]) for name, spec in _SPECS.items()}
    reads = BINDING.reads
    local = mode in ('reset', 'restore')
    if local:
        reads = ('mask', *BINDING.writes)
        layout['mask'] = ((), np.bool_)
        if mode == 'restore':
            for name in schema.STATE:
                layout['initial_' + name] = layout[name]
                reads += ('initial_' + name,)
    elif mode != 'exchange':
        reads += ('particle_valid', 'particle_velocity_new')
        if mode == 'affine':
            layout['affine_new'] = layout['affine']
            reads += ('affine_new',)
        if mode == 'quadratic':
            reads += ('particle_mass',)

    inputs = tuple(name for name in reads if prod(layout[name][0]))
    outputs = tuple(name for name in BINDING.writes if prod(layout[name][0]))
    for name in dict.fromkeys(inputs + outputs):
        shape, dtype = layout[name]
        rows, width = (shape[0], prod(shape[1:])) if shape else (1, 1)
        cx.fields[name] = cx.temp(rows, width, nl.float32 if dtype == np.float32 else nl.int32)
    masks = {}
    if local:
        for name in outputs:
            shape = cx.fields[name].shape
            if shape not in masks:
                masks[shape] = cx.temp(*shape, nl.int32)
                cx.instructions['Vector'] += 1
    emit(cx, model, masks, mode=mode)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    predicates = tuple(tile.slot for tile in masks.values())
    result_slots = tuple(cx.fields[name].slot for name in outputs)
    input_shapes = tuple((128, groups, *layout[name][0]) for name in inputs)
    output_shapes = tuple((128, groups, *layout[name][0]) for name in outputs)
    count = len(inputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None,
               arg32=None, arg33=None, arg34=None, arg35=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                   arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25, arg26,
                   arg27, arg28, arg29, arg30, arg31, arg32, arg33, arg34, arg35)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=sources[index].reshape(shapes[index]))
        for index in predicates:
            rows, width = shapes[index][2:]
            mask = slots[0].broadcast(2, rows).broadcast(3, width)
            nisa.tensor_copy(dst=slots[index], src=mask, engine=nisa.vector_engine)
        execute_ops(slots, ops)
        results = []
        for port, index in enumerate(result_slots):
            result = nl.ndarray(output_shapes[port], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index].reshape(output_shapes[port]))
            results.append(result)
        return tuple(results)

    dtypes = tuple(np.float32 if layout[name][1] == np.float32 else np.int32 for name in inputs)
    program = _BatchKernel(BINDING.segment, reads, BINDING.writes, groups, cx.instructions, cx.peak,
                           kernel, input_shapes, dtypes, inputs, outputs)
    program.layout = layout
    return program
