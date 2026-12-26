"""Model-local PBD program for repeated G=1 resident launches."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.plan import declarations
from neuron_sim.pbd.core.step_pbd import BINDING, _Resident
from neuron_sim.runtime import conv as _conv
from neuron_sim.pbd.core import pbd_step_entry
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.pbd.core import pbd_step_state as ports

OPERATOR = Operator(
    name="pbd_resident",
    summary="Resident program that prepares, advances and commits the PBD step fields of a model.",
    reference=(),
    kernel=("build",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)


def _adapter(name, reads, specs, emit):
    cx = _conv.Context(1)
    inputs = {key: cx.temp(prod(specs[key].shape), 1, nl.float32 if specs[key].dtype == np.float32 else nl.int32)
              for key in reads}
    results = emit(cx, inputs)
    outputs = tuple(tile.slot for tile in results.values())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{name}: {cx.slot_bytes} bytes/partition')

    @nki.jit
    def transfer(arg0, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
                 arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
                 arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11,
                arg12, arg13, arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23)
        tiles = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _conv.execute_ops(tiles, ops)
        result = [nl.ndarray(shapes[slot], dtype=types[slot], buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=tiles[slot])
        return tuple(result)

    return _conv.Kernel(name, tuple(inputs), tuple(results), 1, cx.instructions, cx.slot_bytes, transfer,
                        shapes[:len(inputs)], types[:len(inputs)])


def _prepare(plan, leaf, specs):
    reads = ['pbd_timestep']
    families = [family for family in ports.FAMILIES if getattr(plan, family)]
    packed = {'rest': 'rest', 'compliance': 'compliance', 'constraint_valid': 'valid'}
    if 'rest' in leaf.input_names:
        reads.extend(f'pbd_{family}_{suffix}' for suffix in packed.values() for family in families)
    if 'schedule' in leaf.input_names:
        reads.append('pbd_groups')

    def emit(cx, inputs):
        duration = cx.temp(3, 1)
        for axis in range(3):
            cx.issue('copy', duration.rows(axis, 1), inputs['pbd_timestep'])
        result = {'packed_timestep': duration}
        if 'rest' in leaf.input_names:
            for name, suffix in packed.items():
                count = sum(len(getattr(plan, family)) for family in families)
                target = cx.temp(count, 1, nl.int32 if suffix == 'valid' else nl.float32)
                start = 0
                for family in families:
                    size = len(getattr(plan, family))
                    cx.issue('copy', target.rows(start, size), inputs[f'pbd_{family}_{suffix}'])
                    start += size
                result['packed_' + name] = target
        if 'pbd_groups' in inputs:
            codes = inputs['pbd_groups']
            schedule = cx.temp(codes.shape[0], 3, nl.int32)
            cx.issue('fill', schedule, schedule, 0)
            for bit in range(3):
                mask = cx.temp(*codes.shape, nl.int32)
                cx.issue('mask_bits', mask, codes, 1 << bit)
                number = cx.temp(*codes.shape, nl.int32)
                cx.issue('fill', number, number, bit + 1)
                cx.issue('copy_if', schedule.cols(bit), number, mask)
            result['packed_schedule'] = schedule
        return result

    return _adapter('pbd_prepare', reads, specs, emit)


def _commit(plan, specs, writes, computed):
    def emit(cx, inputs):
        fresh = {name: inputs[value] for name, value in computed.items()}
        fresh['original_position'] = cx.binary('copy', inputs['pbd_position'])
        if plan.mode in ports.HISTORY_MODES:
            fresh['history_multiplier'] = fresh['distance_multiplier']
        if plan.mode == 'compliant':
            fresh['distance_multiplier'] = fresh['multiplier']
        if plan.mode == 'mixed':
            count = sum(len(getattr(plan, family)) for family in ports.FAMILIES)
            start = 0
            for family in ports.FAMILIES:
                size = len(getattr(plan, family))
                if not size:
                    continue
                fresh[family + '_multiplier'] = fresh['multiplier'].rows(start, size)
                if plan.schedule:
                    residual = cx.temp(len(plan.schedule) * size, 1)
                    for sweep in range(len(plan.schedule)):
                        source = fresh['residual'].rows(sweep * count + start, size)
                        cx.issue('copy', residual.rows(sweep * size, size), source)
                    fresh[family + '_residual'] = residual
                start += size
        result, masks = {}, {(1, 1): inputs['pbd_enabled']}
        for key in writes:
            name, old = key.removeprefix('pbd_'), inputs[key]
            source = fresh.get(name)
            if source is None:
                source = cx.temp(*old.shape, cx.dtypes[old.slot])
                cx.issue('fill', source, source, -1 if name.endswith('_slot') else 0)
            if old.shape not in masks:
                ones = cx.binary('fill', old, 1.)
                masks[old.shape] = cx.binary('mul_rows', ones, inputs['pbd_enabled'])
            cx.issue('copy_if', old, source, masks[old.shape])
            result['next_' + name] = old
        return result

    return _adapter('pbd_commit', ('pbd_enabled', *writes, *computed.values()), specs, emit)


def _source(model):
    """The declared PBD advance of ``model``, or None.

    A cpu or simulator Sim declares the advance itself (segment ``step_pbd``: binding ``step_pbd.BINDING``, or
    that binding with the fields of an ``Options.advance`` operator). A Trainium Sim
    declares the leaves of this program instead (``step_pbd._Resident``), each keeping the advance it
    was built from, so a call by name builds the same program the step runs.
    """
    items = declarations(model)
    item = next((item for item in items if item.binding.segment == BINDING.segment), None)
    if item is None:
        item = next((item.source for item in items if isinstance(item, _Resident) and item.source is not None),
                    None)
    return item


def build(model):
    """Build a resident Program using the extension's own (not global layout) fields.

    ``model`` is the model of a Sim with PBD enabled, on any device. On Trainium this is the program
    that ``sim.step()`` already runs; ``ops.run('pbd_resident', model, data, device='trainium')`` runs it
    once more on the Sim's device batch.
    """
    item = _source(model)
    if item is None or not isinstance(getattr(item, 'topology', None), ports.Plan):
        raise ValueError('PBD is not enabled')
    if getattr(item, 'variant', None) is not None:
        raise NotImplementedError(f'the resident PBD program runs only the plan\'s own projection; advance '
                                  f'{item.variant!r} is not available in it')
    plan = item.topology
    if not plan.distance and plan.mode in (*ports.HISTORY_MODES, 'compliant'):
        raise ValueError('resident history and compliant steps require a nonempty distance port')
    public = {field.name: resident.Tensor(field.shape, np.float32 if field.kind == 'real' else np.int32)
              for field in item.state if prod(field.shape)}
    leaf = pbd_step_entry.build(plan)
    specs, slots, steps = {}, {}, []

    def stage(kernel, inputs, outputs):
        for value in inputs.values():
            if value not in specs:
                specs[value] = public[value]
        slots.update({value: value for value in outputs.values()})
        auxiliary = {port: specs[value] for port, value in (*inputs.items(), *outputs.items())}
        node = resident.Stage(kernel.segment, kernel, inputs, outputs, auxiliary=auxiliary)
        steps.append(resident._leaf(node, model, node.name, inputs, outputs, specs))

    inputs = {}
    aliases = {'rest_length': 'distance_rest', 'constraint_valid': 'distance_valid',
               'compliance': 'distance_compliance'}
    if plan.mode in ('mixed', 'distance'):
        prepare = _prepare(plan, leaf, public)
        for name, shape, dtype in zip(leaf.input_names, leaf.shapes, leaf.dtypes, strict=True):
            if 'packed_' + name in prepare.writes:
                inputs[name] = 'packed_' + name
                specs[inputs[name]] = resident.Tensor(shape[2:], dtype)
        stage(prepare, {key: key for key in prepare.reads}, {key: key for key in prepare.writes})
    for name in leaf.input_names:
        inputs.setdefault(name, 'pbd_' + aliases.get(name, name))
    computed = {key: 'solved_' + key for key in leaf.output_names}
    count = sum(len(getattr(plan, family)) for family in ports.FAMILIES)
    for name, value in computed.items():
        if name in ('multiplier', 'residual'):
            specs[value] = resident.Tensor((count,) if name == 'multiplier' else (len(plan.schedule), count))
        else:
            specs[value] = public['pbd_' + name]
    stage(leaf, inputs, computed)
    writes = tuple(key for key in BINDING.writes if key in public)
    commits = {key: 'next_' + key.removeprefix('pbd_') for key in writes}
    specs.update({value: public[key] for key, value in commits.items()})
    specs['pbd_enabled'] = public['pbd_enabled']
    for key in writes:
        specs[key] = public[key]
    commit = _commit(plan, specs, writes, computed)
    stage(commit, {key: key for key in commit.reads}, {key: key for key in commit.writes})
    return resident.Program(tuple(steps), specs, slots, commits)
