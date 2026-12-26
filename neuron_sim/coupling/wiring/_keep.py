"""Keep leaves: the hold of a diverged environment in a resident coupling program on trainium.

A resident coupling program keeps one environment per partition (G=1). Its hold leaf gives a ``(1, 1)`` float32
flag per environment (:data:`FLAG`, made with ``_finite.finite_all``): 1.0 where the environment steps, 0.0 where
it is held. A keep leaf reads that flag and, for each of its values, the value the step computed and what a held
row shows instead: the value at the start of the step (which the leaf also reads) or a number. Each output is the
step's value where the flag is 1.0 and the held value elsewhere.

The leaf selects (a copy under a mask), never multiplies, since a NaN times zero is a NaN: a NaN or an Inf the step
computed in a held row does not reach the output, and a row whose flag is 1.0 gives the step's value with the same
bits. An int32 value is kept under the same float32 mask (``copy_if`` reads the predicate as its bits). Every
operation is one ``conv.execute_ops`` runs (``lt``, ``fill``, ``mul_rows``, ``copy_if``).
"""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.coupling.wiring import _finite
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import resident_plan as resident

# the (1, 1) local flag of a hold leaf: 1.0 where the environment steps, 0.0 where it is held
FLAG = resident.Tensor(())
# the most inputs of one keep leaf: the flag, then one input per value shown as a number and two per kept value
MAX_INPUTS = 25


def _tile(tensor):
    """``(rows, width)`` of the SBUF tile one environment's ``tensor`` is read into."""
    shape = tensor.shape or (1,)
    return shape[0], prod(shape[1:])


def _cost(tensor, kept):
    """Bytes per partition of one value in a keep leaf, at most: two value tiles and a row mask for a kept value;
    one value tile, a row mask and a one-column tile of the number for a value shown as a number."""
    rows, width = _tile(tensor)
    return 4 * (2 * rows * width + rows) if kept else 4 * (rows * width + 2 * rows)


def leaf(segment, tensors, fallbacks):
    """A keep leaf over the values ``tensors`` (one ``resident_plan.Tensor`` each).

    ``fallbacks[i]`` is None to keep value ``i`` at the start of the step in a held row, or the number a held row
    shows instead. The ports are ``keep_flag`` (:data:`FLAG`); per value ``i``, ``keep_old{i}`` (the value at the
    start of the step, a kept value only) and ``keep_new{i}`` (the value the step computed); and the outputs
    ``keep_out{i}``. Raises ValueError for more than :data:`MAX_INPUTS` inputs and ``conv.CapacityError`` when
    the tiles do not fit one partition (:func:`groups` splits the values so that neither happens).
    """
    if not tensors or len(tensors) != len(fallbacks):
        raise ValueError(f'{segment}: expected one fallback per value and at least one value')
    cx = _conv.Context(1)
    flag = cx.temp(1, 1)
    reads, dtypes, tiles = ['keep_flag'], [np.float32], []
    for index, (tensor, fallback) in enumerate(zip(tensors, fallbacks, strict=True)):
        rows, width = _tile(tensor)
        integer = tensor.dtype == np.int32
        kind = nl.int32 if integer else nl.float32
        old = None
        if fallback is None:
            old = cx.temp(rows, width, kind)
            reads.append(f'keep_old{index}')
            dtypes.append(tensor.dtype.type)
        new = cx.temp(rows, width, kind)
        reads.append(f'keep_new{index}')
        dtypes.append(tensor.dtype.type)
        tiles.append((old, new, fallback, integer))
    count = len(reads)
    if count > MAX_INPUTS:
        raise ValueError(f'{segment}: {count} inputs exceed the {MAX_INPUTS} of a keep leaf')
    # 1.0 in a held environment, 0.0 in a stepping one
    held = cx.binary('lt', flag, .5)
    masks, blanks, results = {}, {}, []
    for old, new, fallback, integer in tiles:
        rows, width = new.shape
        if old is not None:
            # a kept value: the value at the start of the step, overwritten in the rows of a stepping environment
            if ('step', rows) not in masks:
                masks['step', rows] = _finite.row_mask(cx, new.cols(0), flag)
            for column in range(width):
                cx.issue('copy_if', old.cols(column), new.cols(column), masks['step', rows])
            results.append(old)
            continue
        # a value shown as a number: the step's value, overwritten in the rows of a held environment
        if ('held', rows) not in masks:
            masks['held', rows] = _finite.row_mask(cx, new.cols(0), held)
        value = int(fallback) if integer else float(fallback)
        key = rows, integer, value
        if key not in blanks:
            blanks[key] = cx.temp(rows, 1, nl.int32 if integer else nl.float32)
            cx.issue('fill', blanks[key], blanks[key], value)
        for column in range(width):
            cx.issue('copy_if', new.cols(column), blanks[key], masks['held', rows])
        results.append(new)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{segment}: {cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(tile.slot for tile in results)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def keep(arg0, arg1, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None, arg9=None,
             arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None, arg16=None, arg17=None,
             arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None, arg24=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13, arg14, arg15,
                arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        values = []
        for slot in outputs:
            value = nl.ndarray(shapes[slot], dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[slot])
            values.append(value)
        return tuple(values)

    writes = tuple(f'keep_out{index}' for index in range(len(tensors)))
    return _conv.Kernel(segment, tuple(reads), writes, 1, cx.instructions, cx.slot_bytes, keep, shapes[:count],
                        tuple(dtypes))


def groups(tensors, fallbacks):
    """The values split into consecutive groups of indices, each one keep leaf: at most :data:`MAX_INPUTS`
    inputs and ``conv.CAPACITY`` bytes per partition."""
    result, current, inputs, size = [], [], 1, 8
    for index, (tensor, fallback) in enumerate(zip(tensors, fallbacks, strict=True)):
        need, cost = 2 if fallback is None else 1, _cost(tensor, fallback is None)
        if current and (inputs + need > MAX_INPUTS or size + cost > _conv.CAPACITY):
            result.append(tuple(current))
            current, inputs, size = [], 1, 8
        current.append(index)
        inputs += need
        size += cost
    if current:
        result.append(tuple(current))
    return tuple(result)


def stages(segment, items, flag):
    """The keep stages of a resident plan, and the values and outputs they define.

    ``items`` holds one ``(name, tensor, declaration, new, old, fallback)`` per program output a held row holds:
    ``tensor`` its ``resident_plan.Tensor``, ``declaration`` what the plan declares it as (a field name or a
    Tensor), ``new`` the local value the step computed, ``old`` the local value a held row keeps (None: the row
    shows the number ``fallback``). ``flag`` is the local name of the hold flag (:data:`FLAG`).

    Returns ``(steps, values, outputs)``: the stages ``<segment>_<k>`` (leaf segment ``segment``), the local
    values ``keep_<name>`` they define with their declarations, and the map from each ``name`` to
    ``keep_<name>``, the value the program commits.
    """
    items = tuple(items)
    if any(old is None and fallback is None for *_, old, fallback in items):
        raise ValueError(f'{segment}: a value a held row does not keep needs a number to show')
    tensors = tuple(item[1] for item in items)
    fallbacks = tuple(None if old is not None else fallback for *_, old, fallback in items)
    steps, values, outputs = [], {}, {}
    for number, chosen in enumerate(groups(tensors, fallbacks)):
        chunk = [items[index] for index in chosen]
        kernel = leaf(segment, tuple(tensors[index] for index in chosen), tuple(fallbacks[index] for index in chosen))
        reads, writes, auxiliary = {'keep_flag': flag}, {}, {'keep_flag': FLAG}
        for index, (name, _tensor, declaration, new, old, _fallback) in enumerate(chunk):
            if old is not None:
                reads[f'keep_old{index}'] = old
                auxiliary[f'keep_old{index}'] = declaration
            reads[f'keep_new{index}'] = new
            writes[f'keep_out{index}'] = outputs[name] = 'keep_' + name
            auxiliary[f'keep_new{index}'] = auxiliary[f'keep_out{index}'] = declaration
            values['keep_' + name] = declaration
        steps.append(resident.Stage(f'{segment}_{number}', kernel, reads, writes, auxiliary=auxiliary))
    return tuple(steps), values, outputs
