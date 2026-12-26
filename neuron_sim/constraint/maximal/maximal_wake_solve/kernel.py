"""Device wake decision, history ownership and ordered maximal-coordinate projection."""

from collections import namedtuple
from dataclasses import dataclass, field
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.constraint.maximal.maximal_ball_joint import kernel as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_hinge import kernel as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_limit import kernel as maximal_joint_limit
from neuron_sim.constraint.maximal.maximal_joint_warmstart import kernel as maximal_joint_warmstart
from neuron_sim.constraint.maximal.maximal_mixed_joint_step import kernel as maximal_mixed_joint_step
from neuron_sim.constraint.maximal.maximal_motor import kernel as maximal_motor
from neuron_sim.constraint.maximal.maximal_slider import kernel as maximal_slider
from neuron_sim.solver.sleep.sleep_island_remap import kernel as sleep_island_remap
from neuron_sim.solver.sleep.sleep_kinematic_wake import kernel as sleep_kinematic_wake
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.constraint.maximal.maximal_wake_solve.static import BINDING

History = namedtuple('History', 'key valid impulse')
WakeSolveResult = namedtuple('WakeSolveResult', BINDING.writes)
_KINDS = ('ball', 'hinge', 'slider')
_op = sleep_island_remap._issue
_constant = sleep_kinematic_wake._constant


def _inputs(group, **fields):
    cx = _conv.Context(group)
    for name, shape in fields.items():
        cx.fields[name] = cx.temp(*shape)
    return cx


def _leaf(cx, stage, outputs, start, end):
    reads = tuple(cx.fields)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    targets = tuple(tile.slot for tile in outputs.values())
    before, middle, after = tuple(cx.ops[:start]), tuple(cx.ops[start:end]), tuple(cx.ops[end:])
    claim_stage = stage == 'claim'
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition')
    cx.instructions['DMA'] = len(reads) + len(targets)

    def execute(inputs):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=value)
        sleep_island_remap.execute_ops(tiles, before)
        if claim_stage:
            maximal_joint_warmstart._execute(tiles, middle)
        else:
            _chol.execute_ops(tiles, middle)
        sleep_island_remap.execute_ops(tiles, after)
        result = []
        for slot in targets:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[slot])
            result.append(output)
        return tuple(result)

    @nki.jit
    def prepare(mass, fixed, kinematic, sleeping, qvel, quiet_time, edges, connected, anchors):
        return execute((mass, fixed, kinematic, sleeping, qvel, quiet_time, edges, connected, anchors))

    @nki.jit
    def claim(dynamic, sleeping, qvel, qacc_warmstart, quiet_time, original_speed, original_seed, first_awake,
              edges, connected, key, old_key, old_valid, old_impulse):
        return execute((dynamic, sleeping, qvel, qacc_warmstart, quiet_time, original_speed, original_seed, first_awake,
                        edges, connected, key, old_key, old_valid, old_impulse))

    @nki.jit
    def project(xpos, xquat, velocity, omega, inv_mass, inv_inertia, dt, beta, ends, local_anchor, local_axis,
                refquat, limits, reference, target_speed, max_force, active, history_slot, impulse, replay):
        return execute((xpos, xquat, velocity, omega, inv_mass, inv_inertia, dt, beta, ends, local_anchor, local_axis,
                        refquat, limits, reference, target_speed, max_force, active, history_slot, impulse, replay))

    function = {'prepare': prepare, 'claim': claim}.get(stage, project)
    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(reads)])
    return _conv.Kernel(f'{BINDING.segment}_{stage}', reads, tuple(outputs), cx.G, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(reads)], dtypes)


def _endpoints(cx, *fields):
    edges = cx.fields['edges']
    for side in range(2):
        hits, *values = sleep_kinematic_wake._gather(cx, edges.cols(side), fields[0].shape[0], fields)
        cx.release(hits)
        yield values


def _prepare(bodies, count, group):
    mask = (bodies, 1, nl.int32)
    cx = _inputs(group, mass=(bodies, 1), fixed=mask, kinematic=mask, sleeping=mask, qvel=(bodies, 6),
                 quiet_time=(bodies, 1), edges=(count, 2, nl.int32), connected=(count, 1, nl.int32), anchors=(count, 6))
    fields = cx.fields
    mobile = cx.binary('lt', fields['fixed'], 1)
    support = cx.select(fields['kinematic'], mobile, 0.)
    positive = cx.binary('greater', fields['mass'], _constant(cx, bodies, 1))
    dynamic = cx.binary('mul', positive, cx.binary('sub', mobile, support))
    sleeping = _constant(cx, bodies, 1, 0, nl.int32)
    cx.issue('copy_if', sleeping, fields['sleeping'], dynamic)
    qvel = sleep_kinematic_wake._masked(cx, fields['qvel'], dynamic)
    quiet = cx.select(dynamic, fields['quiet_time'], 0.)
    (left, first), (right, flip) = _endpoints(cx, dynamic, support)
    valid = _constant(cx, count, 1, 0, nl.int32)
    enabled = _constant(cx, count, 1, 0, nl.int32)
    cx.issue('copy_if', valid, fields['connected'], cx.binary('mul', left, right))
    attached = cx.binary('add', cx.binary('mul', left, flip), cx.binary('mul', right, first))
    cx.issue('copy_if', enabled, fields['connected'], attached)
    pairs = cx.temp(count, 2, nl.int32)
    points = cx.binary('copy', fields['anchors'])
    cx.issue('copy', pairs, fields['edges'])
    for side in range(2):
        cx.issue('copy_if', pairs.cols(side), fields['edges'].cols(1 - side), flip)
        _op(cx, 'overwrite', points.cols(3 * side, 3), fields['anchors'].cols(3 * (1 - side), 3), flip)
    outputs = dict(dynamic=dynamic, sleeping=sleeping, qvel=qvel, quiet_time=quiet, attachments=pairs,
                   local_anchor=points, enabled=enabled, valid=valid)
    return _leaf(cx, 'prepare', outputs, 0, 0)


def _claim(bodies, count, capacity, group):
    scalar, mask, twist = (bodies, 1), (bodies, 1, nl.int32), (bodies, 6)
    cx = _inputs(group, dynamic=scalar, sleeping=mask, qvel=twist, qacc_warmstart=twist, quiet_time=scalar,
                 original_speed=twist, original_seed=twist, first_awake=mask, edges=(count, 2, nl.int32),
                 connected=(count, 1, nl.int32), key=(count, 8, nl.int32), old_key=(capacity, 8, nl.int32),
                 old_valid=(capacity, 1, nl.int32), old_impulse=(capacity, 8))
    fields = cx.fields
    dynamic = fields['dynamic']
    awake = cx.binary('mul', dynamic, cx.binary('lt', fields['sleeping'], 1))
    fixed = cx.temp(*mask)
    cx.issue('lt', fixed, awake, .5)
    sleeping = _constant(cx, bodies, 1, 0, nl.int32)
    cx.issue('copy_if', sleeping, fields['sleeping'], dynamic)
    for name, original in (('qvel', 'original_speed'), ('qacc_warmstart', 'original_seed')):
        _op(cx, 'overwrite', fields[original], fields[name], dynamic)
    quiet = cx.select(dynamic, fields['quiet_time'], 0.)
    (left, first), (right, second) = _endpoints(cx, awake, cx.binary('copy', fields['first_awake']))
    active = cx.select(fields['connected'], cx.binary('ge', cx.binary('add', left, right), 1.), 0.)
    continuing = cx.select(cx.binary('add', first, second), _constant(cx, count, 1), active)
    start = len(cx.ops)
    slots = _constant(cx, count, 1, -1, nl.int32)
    seed = _constant(cx, count, 8)
    zero = _constant(cx, count, 1)
    matches = _constant(cx, count, 1)
    difference = cx.temp(count, 8, nl.int32)
    ordinal = cx.temp(count, 1, nl.int32)
    for index in range(capacity):
        match = cx.binary('mul_rows', continuing, fields['old_valid'].rows(index, 1))
        maximal_joint_warmstart._issue(cx, 'xor', difference, fields['key'], fields['old_key'].rows(index, 1))
        for col in range(8):
            cx.issue('copy_if', match, zero, difference.cols(col))
        cx.issue('add', matches, matches, match)
        cx.issue('fill', ordinal, ordinal, index)
        cx.issue('copy_if', slots, ordinal, match)
        maximal_joint_warmstart._issue(cx, 'choose', seed, fields['old_impulse'].rows(index, 1), match)
        cx.release(match)
    end = len(cx.ops)
    multiple = cx.binary('ge', matches, 2.)
    cx.issue('fill', ordinal, ordinal, -1)
    cx.issue('copy_if', slots, ordinal, multiple)
    _op(cx, 'overwrite', seed, zero, multiple)
    outputs = dict(fixed=fixed, sleeping=sleeping, qvel=fields['original_speed'],
                   qacc_warmstart=fields['original_seed'], quiet_time=quiet, active=active,
                   history_slot=slots, impulse=seed, next_key=fields['key'])
    return _leaf(cx, 'claim', outputs, start, end)


def _replay(cx, kind, pose, axis, block, seed, velocity, omega, inertia, mass):
    arm = _math.emit_rotate(cx, pose[2], pose[1])
    push = seed.cols(0, 3)
    twist = _constant(cx, 1, 3)
    axial = cx.binary('add', cx.binary('sub', seed.cols(5), seed.cols(6)), seed.cols(7))
    if kind == 'hinge':
        axes = block[1]
        twist = _math._scale(cx, axial, axes.rows(0, 1))
        for index, tangent in enumerate(maximal_hinge._tangents(cx, axis, pose[1].rows(0, 1))):
            row = _math.emit_cross(cx, axes.rows(1, 1), tangent)
            twist = _math.emit_scale_add(cx, twist, seed.cols(3 + index), row)
    elif kind == 'slider':
        gap = cx.binary('sub', block.anchors.rows(1, 1), block.anchors.rows(0, 1))
        cx.issue('add', arm.rows(0, 1), arm.rows(0, 1), gap)
        push = _math._scale(cx, axial, block.frame.rows(0, 1))
        for index in range(2):
            push = _math.emit_scale_add(cx, push, seed.cols(index), block.frame.rows(index + 1, 1))
        twist = seed.cols(2, 3)
    pair = maximal_slider._stack(cx, cx.binary('neg', push), push)
    couple = maximal_slider._stack(cx, cx.binary('neg', twist), twist)
    torque = cx.binary('add', _math.emit_cross(cx, arm, pair), couple)
    spin = cx.binary('add', omega, _math.emit_mat_vec(cx, inertia, torque))
    return _math.emit_scale_add(cx, velocity, mass, pair), spin


def _axial(cx, kind, pose, axis, linear, spin, inertia, mass, live, seed, total):
    fields = cx.fields
    dt, beta, old = fields['dt'], fields['beta'], fields['impulse']
    hinge = _constant(cx, 1, 1, float(kind == 'hinge'))
    axial = inertia, mass, axis, hinge, fields['limits'], fields['reference']
    stop = maximal_joint_limit.emit(cx, *pose, linear, spin, *axial, beta, dt, live, old.cols(5, 2))
    motor = maximal_motor.emit(cx, *pose, stop[6], stop[7], *axial, fields['target_speed'], fields['max_force'],
                               dt, live, old.cols(7))
    cx.issue('copy', total.cols(5, 2), stop[5])
    cx.issue('copy', total.cols(7), motor[5])
    cx.issue('copy_if', seed.cols(5, 2), old.cols(5, 2), stop[2])
    value = seed.cols(7)
    cx.issue('copy_if', value, old.cols(7), live)
    zero = _constant(cx, 1, 1)
    for side, bound in enumerate((cx.binary('neg', motor[4]), motor[4])):
        cx.issue('copy_if', bound, zero, motor[2].cols(side))
        clip = cx.binary('greater', value, bound) if side else cx.binary('greater', bound, value)
        cx.issue('copy_if', value, bound, clip)
    return motor[8:10]


def emit(cx, kind):
    """Gather a runtime pair, project or replay, and scatter only responding mobile ends."""
    fields = cx.fields
    names = ('xpos', 'xquat', 'velocity', 'omega', 'inv_mass', 'inv_inertia')
    bodies = fields['xpos'].shape[0]
    hits, xpos, quat, velocity, omega, mass, inertia = sleep_kinematic_wake._gather(
        cx, fields['ends'], bodies, tuple(fields[name] for name in names))
    start = len(cx.ops)
    pose = xpos, quat, fields['local_anchor']
    axes, valid, beta, dt = fields['local_axis'], fields['active'], fields['beta'], fields['dt']
    old = fields['impulse']
    seed, total = (_constant(cx, 1, 8) for _ in range(2))
    axis = None
    if kind == 'ball':
        block = maximal_ball_joint.emit(cx, *pose, velocity, omega, inertia, mass, beta, dt, cx.binary('copy', valid))
        delta, linear, spin, inactive = block[-4:]
        live = cx.binary('lt', inactive, .5)
        for index in range(3):
            cx.issue('copy_if', seed.cols(index), old.cols(index), live)
        cx.issue('add', total.cols(0, 3), delta, old.cols(0, 3))
    else:
        axis, _ = emit_normalize3(cx, axes.rows(0, 1))
        if kind == 'hinge':
            block = maximal_hinge.emit(cx, *pose, axes, velocity, omega, inertia, mass, beta, dt, valid)
            delta, linear, spin, inactive = block[-4:]
            live = cx.binary('lt', inactive, .5)
        else:
            packed = _math._join(cx, mass.rows(0, 1), mass.rows(1, 1))
            block = maximal_slider.emit(cx, *pose, axes.rows(0, 1), fields['refquat'], velocity, omega,
                                        inertia, packed, beta, dt, valid)
            delta, linear, spin, live = block.impulse, block.velocity, block.omega, block.committed
            inactive = cx.binary('lt', live, .5)
        for index in range(5):
            cx.issue('copy_if', seed.cols(index), old.cols(index), live)
            cx.issue('add', total.cols(index), old.cols(index), delta.rows(index, 1))
        linear, spin = _axial(cx, kind, pose, axis, linear, spin, inertia, mass, live, seed, total)
    warm = _replay(cx, kind, pose, axis, block, seed, velocity, omega, inertia, mass)
    slot = fields['history_slot']
    cx.issue('copy_if', slot, _constant(cx, 1, 1, -1, nl.int32), inactive)
    end = len(cx.ops)
    replay = fields['replay']
    _op(cx, 'overwrite', total, seed, replay)
    commit = cx.select(replay, cx.binary('ge', slot, 0), live)
    mobile = cx.binary('greater', mass, _constant(cx, 2, 1))
    cx.issue('mul_rows', mobile, mobile, commit)
    for side in range(2):
        selected = sleep_kinematic_wake._transpose(cx, hits.rows(side, 1))
        cx.issue('mul_rows', selected, selected, mobile.rows(side, 1))
        for name, update, restored in zip(('velocity', 'omega'), (linear, spin), warm, strict=True):
            value = update.rows(side, 1)
            _op(cx, 'overwrite', value, restored.rows(side, 1), replay)
            _op(cx, 'overwrite', fields[name], value, selected)
    outputs = dict(velocity=fields['velocity'], omega=fields['omega'], history_slot=slot, impulse=total,
                   no_response=inactive, responded=live)
    return outputs, start, end


def _project(bodies, kind, group):
    vector, scalar = (bodies, 3), (1, 1)
    cx = _inputs(group, xpos=vector, xquat=(bodies, 4), velocity=vector, omega=vector, inv_mass=(bodies, 1),
                 inv_inertia=(bodies, 9), dt=scalar, beta=scalar, ends=(2, 1, nl.int32), local_anchor=(2, 3),
                 local_axis=(2, 3), refquat=(1, 4), limits=(1, 2), reference=scalar, target_speed=scalar,
                 max_force=scalar, active=scalar, history_slot=(1, 1, nl.int32), impulse=(1, 8),
                 replay=(1, 1, nl.int32))
    return _leaf(cx, kind, *emit(cx, kind))


@dataclass(frozen=True)
class Spec:
    nbody: int
    count: int
    capacity: int
    kinds: tuple
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _dispatch(leaf, data, launch):
    chunks = [launch(leaf, *args) for args in leaf.batches(data)]
    return {name: np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
            for name, parts in zip(leaf.writes, zip(*chunks, strict=True), strict=True)}


def build(m, G=1):
    """Specialize by capacity and family set, never by runtime endpoints or enabled rows."""
    bodies, count = m.nbody, max(1, m.count)
    prepare = _prepare(bodies, count, G)
    wake = sleep_kinematic_wake.build(sleep_kinematic_wake.Spec(bodies, bodies, count, count), G)
    claim = _claim(bodies, count, m.capacity, G)
    free = maximal_free_motion.build(bodies, G)
    project = {kind: _project(bodies, kind, G) for kind in m.kinds}
    pose = maximal_mixed_joint_step.build_pose(bodies, G)

    def schedule(data, launch):
        frame = SimpleNamespace(**vars(data))
        for leaf in (prepare, wake, claim):
            vars(frame).update(_dispatch(leaf, frame, launch))
        frame.velocity, frame.omega = frame.qvel[..., :3], frame.qvel[..., 3:]
        motion = _dispatch(free, frame, launch)
        for name in ('velocity', 'omega', 'inv_mass', 'inv_inertia'):
            setattr(frame, name, motion[name])
        frame.no_response = np.empty_like(frame.active)
        frame.responded = np.empty_like(frame.active)
        seed = frame.impulse.copy()
        for turn in range(-int(data.has_history), data.iterations):
            frame.replay = np.full(data.nenv, turn == -1, np.int32)
            for index, (kind, params) in enumerate(data.parameters):
                pair = SimpleNamespace(**vars(frame))
                vars(pair).update(params)
                pair.ends = frame.edges[:, index]
                pair.local_anchor = frame.anchors[:, index]
                for name in ('active', 'history_slot', 'impulse'):
                    setattr(pair, name, getattr(frame, name)[:, index:index + 1])
                result = _dispatch(project[kind], pair, launch)
                frame.velocity, frame.omega = result['velocity'], result['omega']
                for name in ('history_slot', 'impulse', 'no_response', 'responded'):
                    getattr(frame, name)[:, index:index + 1] = result[name]
            if turn == -1:
                seed = frame.impulse.copy()
        final = _dispatch(pose, frame, launch)
        speed = np.concatenate((frame.velocity, frame.omega), axis=2)
        state = data.state._replace(**final, qvel=speed, qacc_warmstart=frame.qacc_warmstart,
                                    sleeping=frame.sleeping[..., 0].astype(bool))

        def joint_field(value):
            return value.reshape(data.nenv, count)[:, :m.count]

        impulse = frame.impulse[:, :m.count]
        keys = frame.next_key.view(np.int64)[:, :m.count]
        history = History(keys, joint_field(frame.responded).astype(bool), impulse.copy())
        return WakeSolveResult(joint_field(frame.source).astype(bool), frame.wake[..., 0].astype(bool),
                               frame.first_awake[..., 0].astype(bool), joint_field(frame.active).astype(bool),
                               joint_field(frame.no_response).astype(bool), joint_field(frame.history_slot),
                               seed[:, :m.count], impulse, state, frame.quiet_time[..., 0], history,
                               frame.flags.reshape(data.nenv))

    return _conv.LocalPlan(schedule)


def _pack(joints, joint_id, nenv, bodies):
    count = max(1, len(joints))
    keys = np.zeros((nenv, count, 4), np.int64)
    connected = np.zeros((nenv, count), bool)
    anchors = np.zeros((nenv, count, 2, 3), np.float32)
    ids = np.broadcast_to(joint_id, (nenv, len(joints)))
    if ids.size and (ids.dtype.kind not in 'iu' or (ids < 0).any()):
        raise ValueError('expected nonnegative integer joint IDs')
    keys[:, :len(joints), 0] = ids
    parameters = []
    for index, joint in enumerate(joints):
        ends = np.asarray(joint.body_id)
        if (ends.shape != (2,) or ends.dtype.kind not in 'iu' or ends[0] == ends[1]
                or any(not 0 <= body < bodies for body in ends) or np.asarray(joint.valid).dtype != bool):
            raise ValueError('expected distinct in-range endpoints and boolean validity')
        keys[:, index, 1] = _KINDS.index(joint.kind)
        keys[:, index, 2:] = ends
        connected[:, index] = joint.valid
        anchors[:, index] = joint.local_anchor
        same = (keys[:, :index] == keys[:, index:index + 1]).all(-1)
        if (same & connected[:, :index] & connected[:, index:index + 1]).any():
            raise ValueError('duplicate live joint identity')
        params = {}
        for name, tail in (('local_axis', (2, 3)), ('refquat', (4,)), ('limits', (2,)), ('reference', ()),
                           ('target_speed', ()), ('max_force', ())):
            value = getattr(joint, name)
            if joint.kind == 'ball' or (name == 'refquat' and joint.kind == 'hinge'):
                value = 0.
            elif name == 'local_axis' and joint.kind == 'slider':
                value = np.broadcast_to(value, (nenv, 3))[:, None, :]
            params[name] = np.broadcast_to(value, (nenv, *tail))
        parameters.append((joint.kind, params))
    return keys, connected, anchors, parameters


def run(state, quiet_time, prev_xpos, prev_xquat, mass, inertia, force, torque, gravity, dt,
        joints, joint_id, beta, iterations, linear_threshold, angular_threshold, sleep_duration,
        fixed=False, kinematic=False, history=None, *, G=1, launch=None):
    if iterations < 1:
        raise ValueError('expected at least one sweep')
    if any(value.dtype != np.float32 for value in (*state[:4], quiet_time, prev_xpos, prev_xquat,
                                                   mass, inertia, force, torque)):
        raise TypeError('expected float32 state')
    nenv, bodies = state.sleeping.shape

    def expand(value, *tail):
        return np.broadcast_to(value, (nenv, *tail))

    fixed, kinematic = expand(fixed, bodies), expand(kinematic, bodies)
    if any(mask.dtype != bool for mask in (fixed, kinematic, state.sleeping)):
        raise ValueError('expected boolean masks')
    if not np.isfinite(dt).all() or (np.asarray(dt) <= 0).any() or not (mass >= 0).all():
        raise ValueError('expected nonnegative mass and positive finite dt')
    keys, connected, anchors, parameters = _pack(joints, joint_id, nenv, bodies)
    has_history = history is not None
    if has_history and (history.valid.ndim != 2 or len(history.valid) != nenv or history.valid.dtype != bool
                        or history.key.shape != (*history.valid.shape, 4) or history.key.dtype.kind not in 'iu'
                        or history.impulse.shape != (*history.valid.shape, 8) or history.impulse.dtype != np.float32):
        raise ValueError('inconsistent joint history')
    if history is None or not history.valid.shape[1]:
        history = History(np.zeros_like(keys), np.zeros_like(connected), np.zeros((*connected.shape, 8), np.float32))
    model = Spec(bodies, len(joints), history.valid.shape[1], tuple(dict.fromkeys(kind for kind, _ in parameters)))
    data = SimpleNamespace(
        nenv=nenv, dtype=np.float32, state=state, **state._asdict(), quiet_time=quiet_time,
        original_speed=state.qvel, original_seed=state.qacc_warmstart, mass=expand(mass, bodies),
        body_inertia=expand(inertia, bodies, 3, 3), force=force, torque=torque, gravity=expand(gravity, 3),
        dt=expand(dt), beta=expand(beta), iterations=iterations, fixed=fixed, kinematic=kinematic,
        linear_threshold=expand(linear_threshold), angular_threshold=expand(angular_threshold),
        sleep_duration=expand(sleep_duration), support_xpos=np.stack((prev_xpos, state.xpos), axis=2),
        support_xquat=np.stack((prev_xquat, state.xquat), axis=2), connected=connected, anchors=anchors,
        parameters=parameters, edges=keys[..., 2:], key=keys.view(np.int32), has_history=has_history,
        old_key=np.ascontiguousarray(history.key, dtype=np.int64).view(np.int32), old_valid=history.valid,
        old_impulse=history.impulse)
    if launch is None and G == 1:
        return _conv.run_segment(model, data, BINDING.segment)[0]
    return build(model, G).run(data, launch or _conv.Kernel.simulate_batch)
