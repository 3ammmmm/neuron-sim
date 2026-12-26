"""Model-local G=1 child plan for a frame solve and a single rigid handoff."""

from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.plan import StepExtension, declarations
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.pbd.scheduling.pbd_frame_history import kernel as frame
from neuron_sim.coupling.pbd_rigid.pbd_rigid_attachment import kernel as joint
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel as exchange
from neuron_sim.coupling.wiring import _finite
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.pbd.core import pbd_step_state
from neuron_sim.types import Binding, IntegratorType, JointType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_resident",
    summary="Model-local child plan for a PBD frame solve and a single rigid handoff.",
    reference=(),
    kernel=("build", "BINDING", "Resident", "build_resident"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_DRIVES = ('enabled', 'timestep', 'acceleration', 'inv_mass', 'valid', 'distance_constraint_valid',
           'distance_constraint_id', 'distance_endpoints', 'distance_rest_length', 'distance_compliance',
           'reverse', 'body_inv_mass', 'inv_inertia', 'body_valid', 'compliance', 'constraint_valid',
           'routes', 'weights', 'local_anchor', 'node_id', 'rigid_id', 'identity')
_STATE = ('distance_old_valid', 'distance_old_multiplier', 'distance_old_timestep', 'distance_old_constraint_id',
          'distance_old_endpoints', 'distance_old_rest_length', 'distance_old_compliance', 'distance_claimed_slot',
          'distance_initial_multiplier', 'distance_predicted_position', 'distance_projected_position',
          *(f'{key}_{index}' for index in range(2) for key in (*joint._TRACE, 'multiplier')),
          'link_impulse', 'link_angular_impulse', 'body_impulse', 'angular_impulse', 'load', 'multiplier',
          'active', 'solved', 'material_anchor', 'rigid_anchor', 'claimed_slot', 'previous_multiplier',
          'position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega', 'old')
BINDING = Binding('pbd_rigid_resident', (*integrate_euler.BINDING.reads, *('pr_' + key for key in (*_DRIVES, *_STATE))),
                  ('qpos', 'qvel', 'time', *('pr_' + key for key in _STATE)))


def _reaction(links):
    cx = _conv.Context(1)
    reads = ('timestep', 'xpos', 'pre_anchor_0', 'delta_multiplier_0', 'pre_anchor_1', 'delta_multiplier_1')
    writes = ('link_impulse', 'link_angular_impulse', 'body_impulse', 'angular_impulse', 'load')
    step, origin = cx.temp(1, 1), cx.temp(1, 3)
    samples = [(cx.temp(links, 3), cx.temp(links, 3)) for _ in range(2)]
    inverse = emit_recip(cx, step)
    linear, angular = cx.temp(links, 3), cx.temp(links, 3)
    totals = [cx.binary('fill', origin, 0.) for _ in range(2)]
    for row in range(links):
        with frame._scratch(cx):
            changes, torques = [], []
            for points, delta in samples:
                change = cx.binary('neg', delta.rows(row, 1))
                arm = cx.binary('sub', points.rows(row, 1), origin)
                changes.append(change)
                torques.append(_math.emit_cross(cx, arm, change))
            for terms, target, total in zip((changes, torques), (linear, angular), totals, strict=True):
                impulse = _math._scale(cx, inverse, cx.binary('add', *terms))
                cx.issue('copy', target.rows(row, 1), impulse)
                cx.issue('add', total, total, impulse)
    load = _math._scale(cx, inverse, _math._join(cx, *totals))
    outputs = tuple(tile.slot for tile in (linear, angular, *totals, load))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(outputs)

    @nki.jit
    def reaction(timestep, xpos, first, change, second, final):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((timestep, xpos, first, change, second, final)):
            nisa.dma_copy(dst=slots[index], src=value)
        _chol.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel('pbd_rigid_reaction', reads, writes, 1, cx.instructions, cx.slot_bytes,
                        reaction, shapes[:len(reads)])


def _snapshot(spec):
    rows = max(1, spec.links)
    cx = _conv.Context(1)
    parts = [cx.temp(rows, width) for width in (8, 4 + 5 * spec.width, 3, 1, 1, 3)]
    record = _math._join(cx, *parts)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 7

    @nki.jit
    def snapshot(identity, endpoints, local_anchor, compliance, solved, multiplier):
        tiles = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((identity, endpoints, local_anchor, compliance, solved, multiplier)):
            nisa.dma_copy(dst=tiles[index], src=value)
        _conv.execute_ops(tiles, ops)
        result = nl.ndarray(shapes[-1], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[-1])
        return (result,)

    reads = ('identity', 'endpoints', 'local_anchor', 'compliance', 'solved', 'multiplier')
    return _conv.Kernel('pbd_rigid_snapshot', reads, ('old',), 1, cx.instructions, cx.slot_bytes,
                        snapshot, shapes[:record.slot])


def _commit(specs):
    cx = _conv.Context(1)
    cx.temp(1, 1, nl.int32)
    for spec in specs:
        for _ in range(2):
            cx.temp(*spec.shape, nl.int32 if spec.dtype == np.int32 else nl.float32)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions.update(DMA=len(specs) * 3 + 1, Vector=len(specs))

    def select(enabled, pairs):
        mask = nl.ndarray(shapes[0], dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=mask, src=enabled)
        results = []
        for index, pair in enumerate(pairs):
            slot = 2 * index + 1
            shape = shapes[slot]
            target = nl.ndarray(shape, dtype=types[slot], buffer=nl.sbuf)
            source = nl.ndarray(shape, dtype=types[slot], buffer=nl.sbuf)
            nisa.dma_copy(dst=target, src=pair[0])
            nisa.dma_copy(dst=source, src=pair[1])
            predicate = mask.view(nl.uint32).broadcast(2, shape[2]).broadcast(3, shape[3])
            nisa.tensor_copy_predicated(dst=target, src=source, predicate=predicate)
            result = nl.ndarray(shape, dtype=types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=target)
            results.append(result)
        return tuple(results)

    @nki.jit
    def diagnostic(enabled, old0, new0, old1, new1, old2, new2, old3, new3):
        return select(enabled, ((old0, new0), (old1, new1), (old2, new2), (old3, new3)))

    @nki.jit
    def commit(enabled, old0, new0, old1, new1, old2, new2, old3, new3, old4, new4, old5, new5, old6, new6):
        return select(enabled, ((old0, new0), (old1, new1), (old2, new2), (old3, new3),
                                (old4, new4), (old5, new5), (old6, new6)))

    @nki.jit
    def loads(enabled, old0, new0, old1, new1, old2, new2, old3, new3, old4, new4):
        return select(enabled, ((old0, new0), (old1, new1), (old2, new2), (old3, new3), (old4, new4)))

    function = {4: diagnostic, 5: loads, 7: commit}[len(specs)]
    reads = ('enabled', *(f'{prefix}{index}' for index in range(len(specs)) for prefix in ('old', 'new')))
    writes = tuple(f'result{index}' for index in range(len(specs)))
    dtypes = (np.int32, *(spec.dtype for spec in specs for _ in range(2)))
    return _conv.Kernel('pbd_rigid_commit', reads, writes, 1, cx.instructions, cx.slot_bytes,
                        function, shapes, dtypes)


@dataclass(frozen=True)
class Resident:
    topology: pbd_step_state.Plan
    spec: exchange.Spec
    plan: Plan
    extension: StepExtension

    def with_distance(self, pairs):
        """Re-specialize static edges without moving node slots or replacing resident history."""
        if len(pairs) != len(self.topology.distance):
            raise ValueError('distance capacity changed')
        updated = build(replace(self.topology, distance=pairs), self.spec)
        return replace(updated, extension=self.extension)

    def program(self, model):
        """Lower the typed local boundary for Bound without registering global fields."""
        if not any(item is self.extension for item in declarations(model)):
            raise ValueError('wrong resident model')
        specs = self.plan.inputs | self.plan.values
        leaves = tuple(_resident_plan._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs)
                       for stage in self.plan.steps)
        return _resident_plan.Program(leaves, specs, {key: key for key in self.plan.values}, self.plan.outputs)

    def inputs(self, state, ports, enabled, *, initial=False):
        """Pack step-state and joint-port inputs for bind_batch or refresh, never overwrite resident outputs."""
        state.validate()
        data, packed = state.data, ports.data
        count = len(data['position'])
        if state.plan != self.topology or state.committed or ports.spec != self.spec or packed.nenv != count:
            raise ValueError('incompatible resident frame')
        if data['position'].dtype != np.float32 or enabled.shape != (count,) or enabled.dtype != np.bool_:
            raise ValueError('expected float32 frame and boolean environment mask')
        pairs = self.topology.endpoints('distance')
        fields = dict(enabled=enabled, position=data['position'], velocity=data['velocity'],
                      acceleration=data['acceleration'], inv_mass=data['inv_mass'], valid=data['valid'],
                      timestep=data['timestep'], distance_constraint_id=frame._words(data['distance_id']),
                      distance_endpoints=np.broadcast_to(pairs, (count, *pairs.shape)),
                      distance_rest_length=data['distance_rest'], distance_compliance=data['distance_compliance'],
                      distance_constraint_valid=data['distance_valid'])
        result = {}
        for name, tensor in self.plan.inputs.items():
            key = name.removeprefix('pr_')
            if name in self.plan.outputs and not (initial and key in ('position', 'velocity', 'xpos', 'xquat')):
                continue
            if key == 'cold_valid':
                continue
            if key == 'reverse':
                continue
            value = fields[key] if key in fields else getattr(packed, key)
            if not value.size:
                value = np.zeros((count, *tensor.shape), tensor.dtype)
            result[name] = np.asarray(value, tensor.dtype).reshape(count, *tensor.shape)
        return result

    def run(self, batch, launch):
        """Replay the child plan in simulation. Publish only after every batch succeeds."""
        if not any(item is self.extension for item in getattr(type(batch), '_step_owner', ())):
            raise ValueError('wrong resident model')
        if batch.dtype != np.float32 or not batch.nenv:
            raise ValueError('expected nonempty float32 batch')
        outputs = {name: [] for name in self.plan.outputs}
        for start in range(0, batch.nenv, 128):
            indices = np.arange(start, start + 128)
            indices[indices >= batch.nenv] = 0
            slots = {name: getattr(batch, name)[indices, None] for name in self.plan.inputs}
            for stage in self.plan.steps:
                args = tuple(slots[stage.inputs[port]] for port in stage.target.input_names)
                values = launch(stage.target, *args)
                if not isinstance(values, tuple):
                    values = (values,)
                for port, value in zip(stage.target.output_names, values, strict=True):
                    slots[stage.outputs[port]] = value
            for name, source in self.plan.outputs.items():
                outputs[name].append(slots[source][:, 0])
        for name, chunks in outputs.items():
            getattr(batch, name)[:] = np.concatenate(chunks)[:batch.nenv]
        return batch

    def simulate(self, batch):
        return self.run(batch, lambda leaf, *args: leaf.simulate_batch(*args))


def _zero(name):
    """The start and reset value of the resident field ``name``."""
    if name == 'pr_distance_old_timestep':
        return 1
    return -1 if name.endswith('_claimed_slot') else 0


def build(topology, spec, *, integrated=False):
    """Specialize distance topology and joint capacities, not environment data or joint routes."""
    if (topology.mode != 'frame' or len(topology.node_id) != spec.particles
            or spec.old_slots != max(1, spec.links)):
        raise ValueError('expected frame topology and equal current/history capacities')
    edges, links = max(1, len(topology.distance)), max(1, spec.links)
    distance = frame.build(topology.distance, spec.particles, topology.iterations, len(topology.distance))
    initialize = exchange._leaf(spec, 1, 'initialize')
    recover = exchange._leaf(spec, 1, 'recover')
    sweep = exchange._leaf(spec, 1, 'sweep', anchors=integrated) if spec.links and spec.iterations else None
    inputs = {'pr_enabled': Tensor((1, 1), np.int32)}
    values, steps, outputs = {}, [], {}
    kernels = {}

    def stage(name, leaf, sources, targets):
        if leaf.sbuf_peak > _conv.CAPACITY:
            raise _conv.CapacityError(f'{name}: {leaf.sbuf_peak} bytes/partition')
        auxiliary, reads, writes = {}, {}, {}
        for port, shape, dtype in zip(leaf.reads, leaf.shapes, leaf.dtypes, strict=True):
            key = sources.get(port, 'pr_' + port)
            tensor = Tensor(shape[2:], dtype)
            actual = values[key] if key in values else inputs.setdefault(key, tensor)
            if actual != tensor:
                raise ValueError(f'incompatible input {key}')
            reads['local_' + port] = key
            auxiliary['local_' + port] = tensor
        for port in leaf.writes:
            key = name + '_' + port
            writes['local_' + port] = key
            values[key] = auxiliary['local_' + port] = targets[port]
        if leaf.function not in kernels:
            kernels[leaf.function] = replace(leaf, input_names=tuple(reads), output_names=tuple(writes))
        steps.append(Stage(name, kernels[leaf.function], reads, writes, auxiliary=auxiliary))
        return dict(zip(leaf.writes, writes.values(), strict=True))

    shared = ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid')
    sources = {key: 'pr_distance_' + key for key in distance.reads if key not in shared}
    if not topology.warm_start:
        sources['old_valid'] = 'pr_cold_valid'
    targets = dict(predicted_position=Tensor((spec.particles, 3)), projected_position=Tensor((spec.particles, 3)),
                   recovered_velocity=Tensor((spec.particles, 3)), claimed_slot=Tensor((edges, 1), np.int32),
                   initial_multiplier=Tensor((edges, 1)), history_valid=Tensor((edges, 1), np.int32),
                   multiplier=Tensor((edges, 1)), history_timestep=Tensor((1, 1)),
                   history_constraint_id=Tensor((edges, 3), np.int32), history_endpoints=Tensor((edges, 2), np.int32),
                   history_rest_length=Tensor((edges, 1)), history_compliance=Tensor((edges, 1)))
    solved = stage('distance', distance, sources, targets)
    if integrated:
        if spec.bodies != 1 or spec.iterations != 2 or not spec.links:
            raise ValueError('integrated exchange requires one free body and two nonempty sweeps')
        reverse = tuple(pair[::-1] for pair in topology.distance[::-1])
        alternate = frame.build(reverse, spec.particles, topology.iterations, len(reverse))
        other = stage('reverse_distance', alternate, sources, targets)
        ports = distance.writes[:7]
        tensors = tuple(targets[key] for key in ports)
        select = _commit(tensors)
        select_inputs = {'enabled': 'pr_reverse'}
        for index, key in enumerate(ports):
            select_inputs[f'old{index}'] = solved[key]
            select_inputs[f'new{index}'] = other[key]
        selected = stage('order', select, select_inputs, dict(zip(select.writes, tensors, strict=True)))
        solved.update(zip(ports, selected.values(), strict=True))
    groups = {'history': {'distance_old_' + key.removeprefix('history_'): value for key, value in solved.items()
                          if key.startswith('history_') or key == 'multiplier'},
              'distance': {'distance_' + key: solved[key] for key in
                           ('claimed_slot', 'initial_multiplier', 'predicted_position', 'projected_position')}}

    layouts = joint._layouts(spec)
    layouts.update(solved=(links, 1), velocity=(spec.particles, 3), body_velocity=(spec.bodies, 3),
                   omega=(spec.bodies, 3), material_anchor=(links, 3), rigid_anchor=(links, 3),
                   endpoints=(links, 4 + 5 * spec.width), claimed_slot=(links, 1), previous_multiplier=(links, 3),
                   old=(links, 20 + 5 * spec.width))
    for key, width in zip(joint._TRACE, (9, 3, 3 * spec.width, 3, 3, 1), strict=True):
        layouts[key] = (links, width)
    layouts['pre_anchor'] = (links, 3)
    targets = {key: Tensor(shape, np.int32 if key in joint._MASKS else np.float32) for key, shape in layouts.items()}
    current = stage('initialize', initialize, {'predicted_position': solved['projected_position']}, targets)
    if sweep is not None:
        for index in range(spec.iterations):
            current.update(stage(f'sweep_{index}', sweep, current, targets))
            groups[f'trace_{index}'] = {f'{key}_{index}': current[key] for key in (*joint._TRACE, 'multiplier')}
    current.update(stage('recover', recover, current, targets))
    if integrated:
        load = _reaction(links)
        sources = {f'{key}_{index}': f'sweep_{index}_{key}' for index in range(2)
                   for key in ('pre_anchor', 'delta_multiplier')}
        groups['reaction'] = stage('reaction', load, sources, dict(zip(load.writes, map(Tensor, (
            (links, 3), (links, 3), (1, 3), (1, 3), (1, 6))), strict=True)))
    snapshot = stage('snapshot', _snapshot(spec), current, targets)
    groups['joint'] = {key: current[key] for key in ('multiplier', 'active', 'solved', 'material_anchor',
                                                     'rigid_anchor', 'claimed_slot', 'previous_multiplier')}
    groups['motion'] = dict(position=current['points'], velocity=current['velocity'], xpos=current['center'],
                            xquat=current['quat'], body_velocity=current['body_velocity'], omega=current['omega'],
                            old=snapshot['old'])
    selectors = {}
    for group, publish in groups.items():
        tensors = tuple(values[source] for source in publish.values())
        if tensors not in selectors:
            selectors[tensors] = _commit(tensors)
        leaf = selectors[tensors]
        sources = {}
        for index, (key, source) in enumerate(publish.items()):
            sources[f'old{index}'] = 'pr_' + key
            sources[f'new{index}'] = source
        result = stage('commit_' + group, leaf, sources, dict(zip(leaf.writes, tensors, strict=True)))
        outputs.update(zip(('pr_' + key for key in publish), result.values(), strict=True))
    # The start and reset value of a field: 1 for the distance history timestep, -1 for the claimed slots (no slot,
    # as cpu starts ``pbd_claimed_slot`` and ``joint_pbd_claimed_slot``), 0 for the others. A disabled row never
    # writes the claimed slots, so it reads -1 there until it first steps, as on cpu.
    fields = tuple(layout.FieldSpec(name, tensor.shape, 'int' if tensor.dtype == np.int32 else 'real',
                                    'state', name, zero=_zero(name))
                   for name, tensor in inputs.items())
    binding = Binding('pbd_rigid_resident', tuple(inputs), tuple(outputs))
    extension = StepExtension(binding, 'advance', fields)
    return Resident(topology, spec, Plan(inputs, values, tuple(steps), outputs), extension)


def _pose():
    cx = _conv.Context(1)
    pose = cx.temp(1, 7)
    cx.binary('copy', pose.cols(0, 3))
    cx.binary('copy', pose.cols(3, 4))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = 3

    @nki.jit
    def split(qpos):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=qpos)
        _conv.execute_ops(slots, ops)
        position = nl.ndarray(shapes[1], dtype=nl.float32, buffer=nl.shared_hbm)
        orientation = nl.ndarray(shapes[2], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=position, src=slots[1])
        nisa.dma_copy(dst=orientation, src=slots[2])
        return position, orientation

    return _conv.Kernel('pbd_rigid_pose', ('qpos',), ('center', 'quat'), 1, cx.instructions,
                        cx.slot_bytes, split, shapes[:1])


def _handoff():
    cx = _conv.Context(1)
    enabled = cx.temp(1, 1, nl.int32)
    pose, velocity, center, quat, linear, omega = [cx.temp(1, width) for width in (7, 6, 3, 4, 3, 3)]
    local = _math.emit_rotate(cx, omega, _math.emit_quat_inv(cx, quat))
    exchange._put(cx, pose, _math._join(cx, center, quat), enabled)
    exchange._put(cx, velocity, _math._join(cx, linear, local), enabled)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 9

    @nki.jit
    def commit(mask, qpos, qvel, position, orientation, speed, spin):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((mask, qpos, qvel, position, orientation, speed, spin)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        new_pose = nl.ndarray(shapes[1], dtype=nl.float32, buffer=nl.shared_hbm)
        new_speed = nl.ndarray(shapes[2], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=new_pose, src=slots[1])
        nisa.dma_copy(dst=new_speed, src=slots[2])
        return new_pose, new_speed

    reads = ('pr_enabled', 'qpos', 'qvel', 'pr_xpos', 'pr_xquat', 'pr_body_velocity', 'pr_omega')
    return _conv.Kernel('pbd_rigid_handoff', reads, ('qpos', 'qvel'), 1, cx.instructions, cx.slot_bytes,
                        commit, shapes[:7], (np.int32, *(np.float32 for _ in range(6))))


# The resident state the hold flag reads. An enabled row with a NaN or an Inf in one of them (on a valid slot) is
# held: it steps as a disabled row, as the host step (cpu and simulator) holds it (pbd_rigid_step._held).
_HOLD = ('pr_enabled', 'pr_valid', 'pr_position', 'pr_velocity', 'pr_inv_mass', 'pr_distance_old_valid',
         'pr_distance_old_multiplier', 'pr_old')
# The load outputs (the reaction stage's) a held or a disabled row shows as zero, as on cpu and simulator.
_HELD_LOADS = tuple('pr_' + key for key in ('link_impulse', 'link_angular_impulse', 'body_impulse',
                                            'angular_impulse', 'load'))

# The program outputs a held row keeps, as the host step keeps them (pbd_rigid_step._step): the node state, the PBD
# distance history (every ``pr_distance_old_`` output) and the PBD scratch the node step keeps for a row it does not
# step, and the link history. The next step reads the node state and both histories back. A disabled row keeps the
# same outputs but the link history (:data:`_DROPPED`).
_KEPT = ('pr_position', 'pr_velocity', 'pr_old', 'pr_distance_claimed_slot', 'pr_distance_initial_multiplier',
         'pr_distance_predicted_position')
# The kept outputs a disabled (not held) row drops, as the host step drops them: the link history, which cpu and
# simulator zero (``joint_pbd_old_*`` but the IDs) in a row that neither steps nor is held. A zero record has no
# solved flag, so the row resumes with no link history, as after ``set_links`` or a reset.
_DROPPED = ('pr_old',)
# The disabled-row value of a cleared output that is not zero (the host step fills -1 for a slot it claims none in).
_CLEARED_DEFAULTS = {'pr_claimed_slot': -1}
# The most outputs one clear leaf sets.
_CLEAR_CHUNK = 8


def _cleared(outputs):
    """The outputs among ``outputs`` (program output names) a row that does not step (held or disabled) shows as a
    disabled row of the host step does: all but :data:`_KEPT`, the ``pr_distance_old_`` history and the load outputs
    (:data:`_HELD_LOADS`, which the hold leaf already zeroes), in the given order."""
    return tuple(name for name in outputs if name not in _KEPT and name not in _HELD_LOADS
                 and not name.startswith('pr_distance_old_'))


def _kept_columns(width):
    """``(columns, solved)`` of a kept link record (``pr_old``, packed by :func:`_snapshot`) of ``width`` nodes per
    link: the real columns a kept link must hold finite (the node weights, the local anchor, the compliance and the
    multiplier) and the column of its solved flag.

    The record is identity (8), rigid_id (4), ``width`` times node_id (4) and weight (1), local_anchor (3),
    compliance (1), solved (1) and multiplier (3). The identity words are exact small floats."""
    base = 12 + 5 * width
    weights = tuple(12 + 5 * slot + 4 for slot in range(width))
    return (*weights, base, base + 1, base + 2, base + 3, base + 5, base + 6, base + 7), base + 4


def _hold(tensors):
    """The hold leaf of the trainium program: the step's enable flag and the old load outputs a held row commits.

    ``tensors`` are the child plan's input tensors. ``held_enabled`` is ``pr_enabled`` in a row whose state is
    finite and 0 elsewhere: a NaN or an Inf in a valid node's position, velocity or inverse mass, in the PBD
    distance history on a valid slot, in a kept link's weight, anchor, compliance or multiplier, or in the body pose
    and velocity (``qpos``, ``qvel``) holds the row. Values on slots that are not valid (padding) do not count. A
    held row then steps exactly as a disabled one: its bodies take the free Euler prediction and every commit keeps
    its old state. The load outputs a row that does not step commits (``held_pr_*``, in a held row and in a disabled
    row) are zero, as the host step shows none in either; a row that steps passes them through with the same bits
    (the reaction stage then overwrites them).
    """
    cx = _conv.Context(1)
    loads = tuple(name for name in _HELD_LOADS if name in tensors)
    specs = dict(tensors, qpos=Tensor((1, 7)), qvel=Tensor((1, 6)))
    names = (*_HOLD, 'qpos', 'qvel', *loads)
    tiles = {}
    for name in names:
        shape = specs[name].shape
        integer = specs[name].dtype == np.int32
        tiles[name] = cx.temp(shape[0], int(np.prod(shape[1:])), nl.int32 if integer else nl.float32)
    valid = tiles['pr_valid']
    parts = [_finite.masked(cx, tiles[name], valid) for name in ('pr_position', 'pr_velocity', 'pr_inv_mass')]
    parts.append(_finite.masked(cx, tiles['pr_distance_old_multiplier'], tiles['pr_distance_old_valid']))
    old = tiles['pr_old']
    columns, solved = _kept_columns((old.shape[1] - 20) // 5)
    kept = cx.binary('ge', old.cols(solved), .5)
    record = cx.temp(old.shape[0], len(columns))
    cx.issue('fill', record, record, 0.)
    for index, column in enumerate(columns):
        cx.issue('copy_if', record.cols(index), old.cols(column), kept)
    parts += [record, tiles['qpos'], tiles['qvel']]
    finite = _finite.finite_all(cx, parts)
    enabled = cx.temp(1, 1, nl.int32)
    cx.issue('fill', enabled, enabled, 0)
    cx.issue('copy_if', enabled, tiles['pr_enabled'], finite)
    # 1.0 in a row that steps (enabled, state finite), 0.0 in a held or a disabled row
    live = cx.temp(1, 1)
    cx.issue('fill', live, live, 0.)
    cx.issue('copy_if', live, finite, tiles['pr_enabled'])
    results = {'held_enabled': enabled}
    for name in loads:
        value = tiles[name]
        results['held_' + name] = cx.select(_finite.row_mask(cx, value, live), value, 0.)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'pbd_rigid_hold: {cx.slot_bytes} bytes/partition')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(names)
    outputs = tuple(tile.slot for tile in results.values())
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def hold(enabled, valid, position, velocity, inv_mass, old_valid, old_multiplier, old, qpos, qvel,
             link_impulse=None, link_angular_impulse=None, body_impulse=None, angular_impulse=None, load=None):
        args = (enabled, valid, position, velocity, inv_mass, old_valid, old_multiplier, old, qpos, qvel,
                link_impulse, link_angular_impulse, body_impulse, angular_impulse, load)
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

    return _conv.Kernel('pbd_rigid_hold', names, tuple(results), 1, cx.instructions, cx.slot_bytes, hold,
                        shapes[:count], tuple(specs[name].dtype for name in names))


def _clear(tensors, defaults):
    """A clear leaf of the trainium program: the outputs of the rows a flag names set to a disabled row's values of
    the host step.

    ``tensors`` are the program tensors of the outputs to set and ``defaults`` their disabled-row values (-1 for
    ``pr_claimed_slot``, 0 for the others). The leaf reads one ``(1, 1)`` int32 flag, ``clear_keep``: a row where it
    is 0 takes the defaults in each output, a row where it is not 0 passes the outputs through with the same bits.
    The program wires the hold leaf's ``held_enabled`` there for the outputs the next step does not read back
    (:func:`_cleared`: a held and a disabled row both read as on cpu), and ``pr_enabled`` for the link history a
    disabled row drops (:data:`_DROPPED`). The leaf selects (a copy under a mask), so a NaN there does not survive.
    """
    cx = _conv.Context(1)
    keep = cx.temp(1, 1, nl.int32)
    tiles = []
    for tensor in tensors:
        shape = tensor.shape
        tiles.append(cx.temp(shape[0], int(np.prod(shape[1:])), nl.int32 if tensor.dtype == np.int32 else nl.float32))
    count = 1 + len(tiles)
    # 1.0 in a row that takes the defaults (clear_keep 0), 0.0 in a row that passes its outputs through
    flag = cx.temp(1, 1)
    cx.issue('fill', flag, flag, 1.)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', flag, zero, keep)
    for tile, tensor, default in zip(tiles, tensors, defaults, strict=True):
        integer = tensor.dtype == np.int32
        mask = _finite.row_mask(cx, tile, flag)
        value = cx.temp(*tile.shape, nl.int32 if integer else nl.float32)
        cx.issue('fill', value, value, int(default) if integer else float(default))
        cx.issue('copy_if', tile, value, mask)
        cx.release(value)
        cx.release(mask)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'pbd_rigid_clear: {cx.slot_bytes} bytes/partition')
    # the kernel below names nine inputs (the flag and _CLEAR_CHUNK outputs)
    if count > 9:
        raise ValueError(f'pbd_rigid_clear: {count} inputs, at most 9')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(tile.slot for tile in tiles)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def clear(arg0, arg1, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None, arg8=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8)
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

    reads = ('clear_keep', *(f'clear_in{index}' for index in range(len(tiles))))
    writes = tuple(f'clear_out{index}' for index in range(len(tiles)))
    return _conv.Kernel('pbd_rigid_clear', reads, writes, 1, cx.instructions, cx.slot_bytes, clear,
                        shapes[:count], (np.int32, *(tensor.dtype for tensor in tensors)))


def build_resident(model, G=1):
    if (G != 1 or model.nq != 7 or model.nv != 6 or model.na or model.nbody != 2
            or model.jnt_type[0] != JointType.FREE or any(model.body_ipos[1])
            or model.opt.integrator != IntegratorType.EULER):
        raise ValueError('expected one centered free Euler body at G=1')
    runner = next(item.runner for item in declarations(model) if item.binding == BINDING)
    child = runner.plan
    euler = integrate_euler.build(model)
    inputs = {key: key for key in euler.input_names}
    free = {key: 'free_' + key for key in euler.output_names}
    values = {value: key for key, value in free.items()}
    steps = [Stage('predict', euler, inputs.copy(), free)]
    sources = {key: key for key in child.inputs}
    split = _pose()
    for prefix, source in (('', 'qpos'), ('predicted_', free['qpos'])):
        ports = {'center': 'pr_' + prefix + 'xpos', 'quat': 'pr_' + prefix + 'xquat'}
        targets = {key: 'entry_' + name for key, name in ports.items()}
        auxiliary = {key: child.inputs[name] for key, name in ports.items()}
        steps.append(Stage(prefix + 'pose', split, {'qpos': source}, targets, auxiliary=auxiliary))
        for key, name in ports.items():
            sources[name] = targets[key]
            values[targets[key]] = auxiliary[key]
    inputs.update({key: tensor for key, tensor in child.inputs.items() if sources[key] == key})
    # A held row (an enabled row whose PBD state or body pose is not finite, _hold) steps as a disabled one: the
    # exchange and the handoff read the hold leaf's enable flag, and the commits of a held or a disabled row keep
    # zero load outputs.
    hold = _hold(child.inputs)
    held = {port: port for port in hold.writes}
    auxiliary = {port: child.inputs['pr_enabled' if port == 'held_enabled' else port.removeprefix('held_')]
                 for port in hold.writes}
    steps.append(Stage('hold', hold, {port: port for port in hold.reads}, held, auxiliary=auxiliary))
    values.update(auxiliary)
    sources.update({'pr_enabled' if port == 'held_enabled' else port.removeprefix('held_'): port
                    for port in hold.writes})
    outputs = {key: 'next_' + key for key in child.outputs}
    values.update({value: child.inputs[key] for key, value in outputs.items()})
    steps.append(Stage('exchange', child, sources, outputs.copy()))
    commit = _handoff()
    final = {key: 'next_' + key for key in commit.writes}
    # Disabled and held rows keep the free Euler prediction, as on the host path; the other enabled rows take the
    # exchange pose.
    handoff = {key: free[key] if key in ('qpos', 'qvel') else outputs.get(key, key) for key in commit.reads}
    handoff['pr_enabled'] = 'held_enabled'
    steps.append(Stage('handoff', commit, handoff, final))
    values.update({value: key for key, value in final.items()})
    # The outputs the next step does not read back read as a disabled row's of the host step (zero, -1 for the
    # claimed slot) in every row that does not step (held or disabled); the node state and the PBD histories of such
    # a row keep their committed bits. A disabled row also drops its link history (zero), as on cpu; a held row
    # keeps it.
    cleared = _cleared(child.outputs)
    groups = [(names, 'held_enabled') for names in (cleared[start:start + _CLEAR_CHUNK]
                                                    for start in range(0, len(cleared), _CLEAR_CHUNK))]
    dropped = tuple(name for name in _DROPPED if name in child.outputs)
    if dropped:
        groups.append((dropped, 'pr_enabled'))
    for number, (names, keep) in enumerate(groups):
        tensors = tuple(child.inputs[name] for name in names)
        leaf = _clear(tensors, tuple(_CLEARED_DEFAULTS.get(name, 0) for name in names))
        reads = dict(clear_keep=keep)
        reads.update((f'clear_in{index}', outputs[name]) for index, name in enumerate(names))
        writes = {f'clear_out{index}': 'clear_' + name for index, name in enumerate(names)}
        auxiliary = dict(clear_keep=child.inputs['pr_enabled'])
        auxiliary.update((f'clear_in{index}', tensor) for index, tensor in enumerate(tensors))
        auxiliary.update((f'clear_out{index}', tensor) for index, tensor in enumerate(tensors))
        steps.append(Stage(f'clear_{number}', leaf, reads, writes, auxiliary=auxiliary))
        for name, tensor in zip(names, tensors, strict=True):
            values['clear_' + name] = tensor
            outputs[name] = 'clear_' + name
    outputs.update(final, time=free['time'])
    return Plan(inputs, values, tuple(steps), outputs)
