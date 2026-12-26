"""One resident PBD launch per physical batch of PBD step states."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_compliant_step import kernel as pbd_compliant_step
from neuron_sim.pbd.core.pbd_distance_step import kernel as pbd_distance_step
from neuron_sim.pbd.scheduling.pbd_frame_history import kernel as pbd_frame_history
from neuron_sim.pbd.scheduling.pbd_mixed_schedule import kernel as pbd_mixed_schedule
from neuron_sim.pbd.scheduling.pbd_variable_history import kernel as pbd_variable_history
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="pbd_step_entry",
    summary="Kernel that advances one batch of PBD step states in the mode of its plan.",
    reference=(),
    kernel=("build", "BINDING", "reset_kernel", "StepKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('pbd_step_entry', ports.BINDING.reads, ports.BINDING.writes)


def reset_kernel(plan):
    """Select cold nodes and invalidate claims only for requested rows."""
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.pbd.core import pbd_resident

    nodes = resident.Tensor((len(plan.node_id), 3), np.float32)
    flag = resident.Tensor((), np.int32)
    specs = dict(pbd_reset=flag, pbd_enabled=flag, pbd_position=nodes, pbd_velocity=nodes,
                 seed_pbd_position=nodes, seed_pbd_velocity=nodes)
    if plan.mode == 'frame':
        specs['pbd_history_valid'] = resident.Tensor((len(plan.distance),), np.int32)

    def emit(cx, inputs):
        result = {}
        active = cx.temp(1, 1, nl.int32)
        cx.issue('fill', active, active, 0)
        cx.issue('copy_if', active, inputs['pbd_reset'], inputs['pbd_enabled'])
        for name in ('pbd_position', 'pbd_velocity', 'pbd_history_valid'):
            if name not in inputs:
                continue
            value = inputs[name]
            seed = inputs.get('seed_' + name)
            if seed is None:
                seed = cx.temp(*value.shape, nl.int32)
                cx.issue('fill', seed, seed, 0)
            mask = cx.binary('mul_rows', cx.binary('fill', value, 1.), active)
            cx.issue('copy_if', value, seed, mask)
            result['entry_' + name] = value
        return result

    return pbd_resident._adapter('pbd_reset', tuple(specs), specs, emit)


def _history(plan, width):
    """The step state already aligned the old rows. Claim only the matching local row."""
    cx = conv.Context(width)
    nodes, edges = len(plan.node_id), max(1, len(plan.distance))
    fields = cx.fields
    inputs = ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'constraint_valid',
              'rest_length', 'compliance', 'history_timestep', 'history_multiplier', 'history_compliance',
              'history_valid', 'history_slot')
    for name in inputs:
        rows = nodes if name in inputs[1:6] else 1 if name.endswith('timestep') else edges
        integer = name.endswith(('valid', 'slot'))
        fields[name] = cx.temp(rows, 3 if name in inputs[1:4] else 1, nl.int32 if integer else nl.float32)
    slots = cx.temp(edges, 1, nl.int32)
    old_step = cx.binary('fill', fields['history_timestep'], 1.)
    for index in range(edges):
        row = slots.rows(index, 1)
        cx.issue('fill', row, row, index)
        cx.issue('copy_if', old_step, fields['history_timestep'], fields['history_valid'].rows(index, 1))
    fields.update(old_valid=fields['history_valid'], old_multiplier=fields['history_multiplier'],
                  old_compliance=fields['history_compliance'], old_rest_length=fields['rest_length'],
                  old_timestep=old_step, constraint_id=slots, old_constraint_id=slots)
    for name in ('predicted_position', 'projected_position', 'recovered_velocity'):
        fields[name] = cx.temp(nodes, 3)
    for name in ('claimed_slot', 'initial_multiplier', 'history_valid', 'multiplier'):
        fields[name] = cx.temp(edges, 1, nl.int32 if name in ('claimed_slot', 'history_valid') else nl.float32)
    if plan.mode == 'batch':
        fields['reset'] = cx.temp(1, 1, nl.int32)
        cx.issue('fill', fields['reset'], fields['reset'], 0)
        fields['invalid_timestep'] = cx.temp(1, 1, nl.int32)
        pbd_variable_history.emit(cx, (plan.distance, plan.distance, plan.iterations), ())
        execute = pbd_variable_history._execute
    else:
        pairs = cx.temp(edges, 2, nl.int32)
        for index, pair in enumerate(plan.distance):
            for axis, node in enumerate(pair):
                part = pairs.rows(index, 1).cols(axis)
                cx.issue('fill', part, part, node)
        fields.update(endpoints=pairs, old_endpoints=pairs)
        count = len(plan.distance) if plan.warm_start else 0
        pbd_frame_history.emit(cx, (plan.distance, count, plan.iterations), ())
        execute = pbd_frame_history._execute
    claimed = fields['claimed_slot']
    cx.issue('copy_if', claimed, fields['history_slot'], cx.binary('ge', claimed, 0))
    solved = fields['history_valid']
    next_slot = cx.temp(edges, 1, nl.int32)
    cx.issue('fill', next_slot, next_slot, -1)
    cx.issue('copy_if', next_slot, slots, solved)
    fields.update(position=fields['projected_position'], velocity=fields['recovered_velocity'],
                  history_slot=next_slot, history_compliance=cx.select(solved, fields['compliance'], 0.),
                  history_timestep=fields['timestep'], distance_multiplier=fields['multiplier'])
    writes = ('position', 'velocity', 'predicted_position', 'claimed_slot', 'initial_multiplier', 'history_valid',
              'distance_multiplier', 'history_slot', 'history_compliance', 'history_timestep')
    outputs = tuple(fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def advance(timestep, position, velocity, acceleration, inv_mass, valid, enabled, rest, compliance,
                old_dt, old_multiplier, old_compliance, old_valid, old_slot):
        tiles = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((timestep, position, velocity, acceleration, inv_mass, valid, enabled, rest,
                                       compliance, old_dt, old_multiplier, old_compliance, old_valid, old_slot)):
            nisa.dma_copy(dst=tiles[index], src=value)
        execute(tiles, ops)
        result = [nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm) for slot in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=tiles[slot])
        return tuple(result)

    types = tuple(np.int32 if name.endswith(('valid', 'slot')) else np.float32 for name in inputs)
    return conv.Kernel(BINDING.segment, inputs, writes, width, cx.instructions, cx.slot_bytes,
                       advance, shapes[:len(inputs)], types)


def _groups(plan):
    return max(map(len, plan.schedule), default=0)


class StepKernel(conv.Kernel):
    def __init__(self, plan, leaf):
        super().__init__(BINDING.segment, BINDING.reads, BINDING.writes, leaf.G, leaf.instructions,
                         leaf.sbuf_peak, leaf.function, leaf.shapes, leaf.dtypes,
                         leaf.input_names or leaf.reads, leaf.output_names or leaf.writes)
        self.plan = plan

    def batches(self, state):
        state.validate()
        plan, data = state.plan, state.data
        if state.committed or data['position'].dtype != np.float32:
            raise ValueError('expected uncommitted float32 PBD input')
        if (any(getattr(plan, name) != getattr(self.plan, name) for name in
                ('node_id', *ports.FAMILIES, 'mode', 'iterations', 'substeps', 'warm_start'))
                or len(plan.schedule) != len(self.plan.schedule) or _groups(plan) > _groups(self.plan)):
            raise ValueError('incompatible PBD specialization')
        count = len(data['position'])
        packed = SimpleNamespace(nenv=count, **data)
        if plan.mode in ('mixed', 'distance'):
            packed.timestep = np.broadcast_to(data['timestep'][:, None], (count, 3))
        if plan.mode == 'mixed':
            for target, suffix in (('rest', 'rest'), ('compliance', 'compliance'), ('constraint_valid', 'valid')):
                setattr(packed, target, np.concatenate([data[f'{family}_{suffix}'] for family in ports.FAMILIES], 1))
            codes = np.zeros((len(plan.schedule), _groups(self.plan), 3), np.int32)
            for sweep, groups in enumerate(plan.schedule):
                for index, group in enumerate(groups):
                    codes[sweep, index, :len(group)] = [ports.FAMILIES.index(name) + 1 for name in group]
            packed.schedule = np.broadcast_to(codes, (count, *codes.shape))
        else:
            packed.rest_length = data['distance_rest']
            packed.compliance = data['distance_compliance']
            packed.constraint_valid = data['distance_valid']
            if not plan.distance:
                for name in self.input_names:
                    value = getattr(packed, name)
                    if value.shape[1:] == (0,):
                        setattr(packed, name, np.zeros((count, 1), value.dtype))
        yield from super().batches(packed)

    def run(self, state, launch):
        chunks = [launch(self, *args) for args in self.batches(state)]
        data = {name: value.copy() for name, value in state.data.items()}
        count = len(data['position'])
        for name, parts in zip(self.output_names, zip(*chunks, strict=True), strict=bool(count)):
            values = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
            if name in ('multiplier', 'residual'):
                capacity = sum(len(getattr(state.plan, key)) for key in ports.FAMILIES)
                if not capacity:
                    continue
                rows = values.reshape(count, -1, capacity)
                start = 0
                for family in ports.FAMILIES:
                    target = data[f'{family}_{name}']
                    stop = start + target.shape[-1]
                    target[:] = rows[:, :, start:stop].reshape(target.shape)
                    start = stop
            elif data[name].size:
                data[name][:] = values.reshape(data[name].shape)
        if state.plan.mode in ports.HISTORY_MODES:
            data['history_multiplier'][:] = data['distance_multiplier']
        output = ports.StepState(state.plan, data, committed=True)
        output.validate()
        return output

    def simulate(self, state):
        return self.run(state, lambda kernel, *args: kernel.simulate_batch(*args))


def build(m, G=1):
    """Build from a Plan or StepState; no per-environment inputs are captured."""
    plan = m.plan if isinstance(m, ports.StepState) else m
    nodes = len(plan.node_id)
    if not nodes:
        raise ValueError('expected at least one node')
    pairs = plan.endpoints('distance')
    if plan.mode == 'mixed':
        topology = tuple(plan.endpoints(name) for name in ports.FAMILIES)
        leaf = pbd_mixed_schedule.build((nodes, *topology, len(plan.schedule), _groups(plan)), G)
    elif plan.mode == 'distance':
        leaf = pbd_distance_step.build((nodes, pairs, plan.iterations), G)
    elif plan.mode == 'compliant':
        leaf = pbd_compliant_step.build(pairs, nodes, plan.iterations, plan.substeps, G)
    else:
        leaf = _history(plan, G)
    if leaf.sbuf_peak > conv.CAPACITY:
        raise conv.CapacityError(f'{leaf.sbuf_peak} bytes/partition exceeds {conv.CAPACITY}')
    return StepKernel(plan, leaf)
