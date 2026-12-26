"""One ordered mixed joint sweep and a single maximal COM state commit."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.max_point_line import reference as max_point_line
from neuron_sim.constraint.maximal.maxcoord_latch import reference as maxcoord_latch
from neuron_sim.constraint.maximal.max_point_plane import reference as max_point_plane
from neuron_sim.constraint.maximal.max_universal_limits import reference as max_universal_limits
from neuron_sim.constraint.maximal.maximal_axis_alignment import reference as maximal_axis_alignment
from neuron_sim.constraint.maximal.maximal_ball_joint import reference as maximal_ball_joint
from neuron_sim.constraint.maximal.maximal_bushing import reference as maximal_bushing
from neuron_sim.constraint.maximal.maximal_clearance import reference as maximal_clearance
from neuron_sim.constraint.maximal.maximal_cylindrical import reference as maximal_cylindrical
from neuron_sim.constraint.maximal.maximal_differential import reference as maximal_differential
from neuron_sim.constraint.maximal.maximal_distance import reference as maximal_distance
from neuron_sim.constraint.maximal.maximal_fixed import reference as maximal_fixed
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_gear_joint import reference as maximal_gear_joint
from neuron_sim.constraint.maximal.maximal_hinge import reference as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_latch import reference as maximal_joint_latch
from neuron_sim.constraint.maximal.maximal_joint_limit import reference as maximal_joint_limit
from neuron_sim.constraint.maximal.maximal_joint_warmstart import reference as maximal_joint_warmstart
from neuron_sim.constraint.maximal.maximal_planar import reference as maximal_planar
from neuron_sim.constraint.maximal.maximal_rack_joint import reference as maximal_rack_joint
from neuron_sim.constraint.maximal.maximal_screw import reference as maximal_screw
from neuron_sim.constraint.maximal.maximal_slider import reference as maximal_slider
from neuron_sim.constraint.maximal.maximal_spring_link import reference as maximal_spring_link
from neuron_sim.constraint.maximal.maximal_swing_twist_limits import reference as maximal_swing_twist_limits
from neuron_sim.constraint.maximal.maximal_universal_joint import reference as maximal_universal_joint

_LOADS = ('bushing', 'spring')
# warm-started kinds: type tag = position + 1, rows of the warm-start frame (linear xyz, angular xyz)
_WARM = {'ball': (1, 1, 1, 0, 0, 0), 'hinge': (1, 1, 1, 1, 1, 0), 'slider': (1, 1, 0, 1, 1, 1),
         'fixed': (1, 1, 1, 1, 1, 1)}
# per-joint state: name -> shape after the joint axis, boolean
_STATE = {'locked': ((), True), 'latch_ref_pos': ((3,), False), 'latch_ref_quat': ((4,), False),
          'latch_target': ((), False), 'angle': ((), False)}
_HISTORY = {'history_valid': ((), True), 'history_frame': ((3, 3), False), 'history_active': ((6,), True),
            'history_impulse': ((6,), False)}


class JointStepResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    anchors: np.ndarray
    anchor_velocity: np.ndarray
    impulse: np.ndarray
    no_response: np.ndarray


def _other(kind, params, local, position, orientation, offsets, joint, speeds, spins, inv_inertia, inv_mass,
           beta, dt, valid):
    """Project one joint of a kind beyond ball, hinge, slider and fixed with its own operator.

    Returns the projected speeds of both ends, the row impulses (nenv, rows) and no_response.
    """
    if kind == 'point_line':
        result = max_point_line.run(position, orientation, offsets, local(joint.local_axis, 3), speeds, spins,
                                    inv_inertia, inv_mass, beta, dt, valid)
        rows = result.impulse
    elif kind == 'point_plane':
        result = max_point_plane.run(position, orientation, offsets, speeds, spins, inv_inertia, inv_mass,
                                     local(params['local_normal'], 3), beta, dt, valid)
        rows = result.impulse[:, None]
    elif kind == 'cylindrical':
        result = maximal_cylindrical.run(position, orientation, offsets, local(joint.local_axis, 2, 3), speeds,
                                         spins, inv_inertia, inv_mass, beta, dt, valid)
        rows = result.impulse
    elif kind == 'universal' and 'limits' in params:
        extra = {'iterations': params['iterations']} if 'iterations' in params else {}
        if 'local_zero' in params:
            extra['local_zero'] = local(params['local_zero'], 2, 3)
        result = max_universal_limits.run(position, orientation, offsets, local(joint.local_axis, 2, 3), speeds,
                                          spins, inv_inertia, inv_mass, params['limits'], params.get('reference', 0),
                                          beta, dt, valid, **extra)
        rows = np.concatenate((result.joint_impulse, result.impulse[..., 0] - result.impulse[..., 1]), axis=1)
    elif kind == 'universal':
        result = maximal_universal_joint.run(position, orientation, offsets, local(joint.local_axis, 2, 3), speeds,
                                             spins, inv_inertia, inv_mass, beta, dt, valid)
        rows = result.impulse
    elif kind == 'planar':
        result = maximal_planar.run(position, orientation, offsets, local(params['local_frame'], 2, 2, 3), speeds,
                                    spins, inv_inertia, inv_mass, beta, dt, valid)
        rows = result.impulse
    elif kind == 'axis':
        rotation = _math.quat_to_mat(orientation)
        body = rotation.swapaxes(-1, -2) @ inv_inertia @ rotation
        result = maximal_axis_alignment.run(position, orientation, local(joint.local_axis, 2, 3), speeds, spins,
                                            body, beta, dt, params.get('compliance', 0), valid)
        rows = result.impulse
    elif kind == 'distance':
        extra = {name: params[name] for name in ('target_speed', 'compliance', 'damping', 'iterations')
                 if name in params}
        result = maximal_distance.run(position, orientation, offsets[:, None], speeds, spins, inv_inertia, inv_mass,
                                      ((0, 1),), params['target'], dt, valid=valid[:, None], **extra)
        return result.velocity, result.omega, result.impulse, result.no_response[:, 0]
    elif kind == 'clearance':
        extra = {name: params[name] for name in ('compliance', 'damping') if name in params}
        result = maximal_clearance.run(position, orientation, offsets, speeds, spins, inv_inertia, inv_mass,
                                       params['limits'], dt, valid=valid, **extra)
        rows = result.impulse[:, None]
    else:
        raise ValueError(f'unknown joint kind {kind!r}')
    return result.velocity, result.omega, rows, result.no_response


def _loads(joints, xpos, xquat, velocity, omega, mass, inertia, force, torque, dt, fixed, active):
    """Add the step-entry loads of the bushing and spring joints to the free-motion loads."""
    loaded = [(index, joint) for index, joint in enumerate(joints) if joint.kind in _LOADS]
    if not loaded:
        return force, torque
    nenv, nbody = xpos.shape[:2]
    dtype = xpos.dtype
    force = np.array(np.broadcast_to(force, xpos.shape), dtype=dtype)
    torque = np.array(np.broadcast_to(torque, xpos.shape), dtype=dtype)
    mass = np.broadcast_to(mass, (nenv, nbody))
    inertia = np.broadcast_to(inertia, (nenv, nbody, 3, 3))
    fixed = np.broadcast_to(fixed, (nenv, nbody))
    for index, joint in loaded:
        params = dict(joint.params)
        ends = np.asarray(joint.body_id)
        anchor = np.broadcast_to(np.asarray(joint.local_anchor, dtype=dtype), (nenv, 2, 3))
        if joint.kind == 'bushing':
            result = maximal_bushing.run(xpos[:, ends], xquat[:, ends], velocity[:, ends], omega[:, ends],
                                         mass[:, ends], inertia[:, ends], anchor, joint.local_quat,
                                         params['stiffness'], params.get('damping', 0), dt,
                                         fixed=fixed[:, ends], valid=active[:, index])
            force[:, ends] += result.force
            torque[:, ends] += result.torque
        else:
            result = maximal_spring_link.run(xpos, xquat, velocity, omega, mass, inertia, (tuple(ends),),
                                             anchor[:, None], params['rest_length'], params['stiffness'],
                                             params.get('damping', 0), dt,
                                             tension_only=params.get('tension_only', False),
                                             valid=active[:, index][:, None], fixed=fixed)
            force += result.force
            torque += result.torque
    return force, torque


def _warm_frame(kind, local_axis, orientation):
    """World rows of a base joint's warm-start frame; hinge and slider put their free axis third.

    The hinge rows are the tangents its projection measures tilt along, the slider rows its frame.
    """
    nenv = len(orientation)
    if kind in ('ball', 'fixed'):
        return np.broadcast_to(np.eye(3, dtype=orientation.dtype), (nenv, 3, 3))
    if kind == 'hinge':
        unit = _math.normalize(local_axis[:, 0])
        tangents = _math.rotate(np.stack(_math.orthogonals(unit), axis=1), orientation[:, :1])
        return np.concatenate((tangents, _math.rotate(unit, orientation[:, 0])[:, None]), axis=1)
    return _math.rotate(_math.make_frame(local_axis), orientation[:, :1])[:, (1, 2, 0)]


def _warm_rows(kind, result, frame):
    """A base joint's end-1 row impulse as linear then angular impulse along its warm-start frame rows."""
    rows = result.impulse
    if kind == 'ball':
        linear, angular = rows, np.zeros_like(rows)
    elif kind == 'fixed':
        linear, angular = rows[:, :3], rows[:, 3:]
    elif kind == 'hinge':
        linear = rows[:, :3]
        angular = np.einsum('er,eri->ei', rows[:, 3:], np.cross(result.axes[:, 1:2], frame[:, :2]))
    else:
        linear = np.einsum('er,eri->ei', rows[:, :2], result.frame[:, 1:])
        angular = rows[:, 2:]
    return np.concatenate((np.einsum('eij,ej->ei', frame, linear), np.einsum('eij,ej->ei', frame, angular)),
                          axis=1)


def run(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
        joints, beta, active=True, fixed=False, kinematic=False) -> JointStepResult:
    """Advance world COM states (env, body, xyz/wxyz) in free-motion conventions.

    Pass the first four outputs back as the next step's first four inputs.
    active broadcasts to (env, joint); beta and dt to (env,). Each joint
    sees the preceding joints' speeds at the original pose. Diagnostics are
    the two physical anchor positions and speeds just before that projection
    and its end-1 row impulse, zero padded to six in the leaf solver's basis.
    Fixed reference offsets and slider frame motion affect the constraint,
    not the reported physical anchors. Disabled rows do not pin free bodies.
    The further kinds of Joint are projected by their own operators in the
    same order; impulse reports their first six rows.
    Bushing and spring joints add their loads, evaluated at the input state,
    to force and torque before free motion and are not projected. Hinge and
    slider stops follow their projection (impulse slot 5: lower minus upper
    stop impulse); limited universal joints report four joint rows and one
    signed stop impulse per axis; gear joints report their one row. Ball
    swing and twist limits run after the whole sweep (impulse slots 3 to 5).
    Screw, rack, differential and latch joints and hinge or slider latches
    start from cleared history and released locks here; advance carries
    their state between steps.
    """
    return advance(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
                   joints, beta, active, fixed, kinematic)[0]


def advance(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt,
            joints, beta, active=True, fixed=False, kinematic=False, *, warmstart=False, state=None, drift=None):
    """Run one step as run does and return it with the per-joint state carried to the next step.

    state maps the lock command (env, joint) and the state the previous step
    returned: locked, latch_ref_pos, latch_ref_quat (latch joints),
    latch_target (hinge and slider latches), angle (screw: unwrapped twist
    minus reference; rack: unwrapped twist) and, with warmstart, the
    maximal_joint_warmstart history as history_valid, history_frame,
    history_active and history_impulse (joint ID = joint index, body pair =
    body_id). A missing entry starts cleared. Screw joints report five rows,
    rack joints lower minus upper flank impulse in slot 0, differential
    joints their row impulse in slot 0, latch joints six rows; a hinge or
    slider latch adds its impulse to slot 5. Warm starting replays the
    history on the free-motion velocities before the sweep and keeps the
    seed plus the sweep's impulse, for ball, hinge, slider and fixed joints
    without params.

    drift replaces the drift correction of the ball joints: they are
    projected with beta zero, and after the integration
    drift(xpos, xquat, inv_mass, inv_inertia, body_id, local_anchor, dt,
    valid) returns the corrected (xpos, xquat) of every body. It receives
    the integrated pose, the free-motion inverse mass, the body-frame
    inverse inertia, the ball joints' bodies (link, 2) and anchors
    (env, link, 2, 3), dt as given and their activity (env, link).
    """
    nenv, nbody = xpos.shape[:2]
    dtype = xpos.dtype
    slots = (nenv, len(joints))
    active = np.broadcast_to(active, slots)
    if active.dtype != np.bool_:
        raise ValueError('expected boolean joint activity')
    state = {} if state is None else state
    count = len(joints)

    def carried(name, table):
        tail, flag = table[name]
        value = state.get(name, False if flag else 0)
        return np.array(np.broadcast_to(value, slots + tail), dtype=bool if flag else dtype)

    lock = np.broadcast_to(state.get('lock', False), slots)
    if lock.dtype != np.bool_:
        raise ValueError('expected boolean lock')
    after = {name: carried(name, _STATE) for name in _STATE}
    locked, ref_pos, ref_quat, target, angle = (after[name] for name in _STATE)
    force, torque = _loads(joints, xpos, xquat, velocity, omega, mass, inertia, force, torque, dt, fixed, active)
    free = maximal_free_motion.run(xpos, xquat, velocity, omega, mass, inertia, force, torque,
                                   gravity, dt, fixed, kinematic)
    anchors = np.empty(slots + (2, 3), dtype)
    anchor_velocity = np.empty_like(anchors)
    impulse = np.zeros(slots + (6,), dtype)
    no_response = np.empty(slots, bool)
    linear, spin = free.velocity, free.omega
    dynamic = free.inv_mass > 0

    def local(value, *shape):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        return np.broadcast_to(field, (nenv, *shape))

    if warmstart:
        if any(joint.kind not in _WARM or joint.params for joint in joints):
            raise ValueError('warm starting takes ball, hinge, slider and fixed joints without params')
        ids = np.broadcast_to(np.arange(count), slots)
        types = np.broadcast_to(np.asarray([tuple(_WARM).index(joint.kind) + 1 for joint in joints], int), slots)
        tied = np.broadcast_to(np.asarray([joint.body_id for joint in joints], int).reshape(count, 2),
                               slots + (2,))
        frames = np.empty(slots + (3, 3), dtype)
        levers = np.empty(slots + (2, 3), dtype)
        for index, joint in enumerate(joints):
            ends = np.asarray(joint.body_id)
            along = local(joint.local_axis, 2, 3) if joint.kind == 'hinge' else local(joint.local_axis, 3)
            frames[:, index] = _warm_frame(joint.kind, along, xquat[:, ends])
            levers[:, index] = _math.rotate(local(joint.local_anchor, 2, 3), xquat[:, ends])
            # end 0 levers as its projection applies the rows: slider at anchor 1, fixed at its target
            if joint.kind == 'slider':
                levers[:, index, 0] = xpos[:, ends[1]] + levers[:, index, 1] - xpos[:, ends[0]]
            elif joint.kind == 'fixed':
                mount = _math.quat_mul(xquat[:, ends[0]], local(joint.local_quat, 2, 4)[:, 0])
                levers[:, index, 0] += _math.rotate(local(joint.ref_pos, 3), mount)
        masks = np.broadcast_to(np.asarray([_WARM[joint.kind] for joint in joints], bool).reshape(count, 6),
                                slots + (6,))
        current = maximal_joint_warmstart.JointFrame(ids, types, tied, active.copy(), frames, masks)
        history = {name: carried(name, _HISTORY) for name in _HISTORY}
        valid = history['history_valid']
        previous = maximal_joint_warmstart.JointFrame(
            np.where(valid, ids, 0), np.where(valid, types, 0), np.where(valid[..., None], tied, 0), valid,
            history['history_frame'], history['history_active'])
        seeded = maximal_joint_warmstart.run(
            maximal_joint_warmstart.JointHistory(previous, history['history_impulse']), current, levers,
            -np.inf, np.inf, free.inv_mass, free.inv_inertia, np.concatenate((linear, spin), axis=-1))
        linear, spin = seeded.velocity[..., :3].copy(), seeded.velocity[..., 3:].copy()
        totals = seeded.history.impulse.copy()

    for index, joint in enumerate(joints):
        ends = np.asarray(joint.body_id)
        if (ends.shape != (2,) or not np.issubdtype(ends.dtype, np.integer) or ends[0] == ends[1]
                or np.any(ends < 0) or np.any(ends >= nbody)):
            raise ValueError('expected two distinct in-range integer body IDs')
        position, orientation = xpos[:, ends], xquat[:, ends]
        speeds, spins = linear[:, ends], spin[:, ends]
        offsets = local(joint.local_anchor, 2, 3)
        arms = _math.rotate(offsets, orientation)
        anchors[:, index] = position + arms
        anchor_velocity[:, index] = speeds + np.cross(spins, arms)
        params = dict(joint.params)
        if joint.kind in _LOADS:
            no_response[:, index] = ~active[:, index]
            continue
        if joint.kind == 'gear':
            pairs = (tuple(joint.body_id), params['pair'])
            ends_anchor = np.stack((offsets, local(params.get('pair_anchor', 0), 2, 3)), axis=1)
            gear = maximal_gear_joint.run(xpos, xquat, ends_anchor, linear, spin, free.inv_inertia, free.inv_mass,
                                          pairs, local(joint.local_axis, 2, 3), params['hinge'], params['ratio'],
                                          params.get('reference', 0), beta, dt, active[:, index])
            no_response[:, index] = ~gear.committed
            impulse[:, index, 0] = gear.impulse
            commit = (dynamic & gear.committed[:, None])[..., None]
            linear[...] = np.where(commit, gear.velocity, linear)
            spin[...] = np.where(commit, gear.omega, spin)
            continue
        if joint.kind in ('rack', 'differential'):
            if joint.kind == 'rack':
                ends_anchor = np.stack((offsets, local(params.get('pair_anchor', 0), 2, 3)), axis=1)
                coupled = maximal_rack_joint.run(xpos, xquat, ends_anchor, linear, spin, free.inv_inertia,
                                                 free.inv_mass, (tuple(joint.body_id), params['pair']),
                                                 local(joint.local_axis, 2, 3), params['pitch'],
                                                 params.get('sign', 1), params.get('reference', 0),
                                                 params.get('backlash', 0), beta, dt, active[:, index],
                                                 angle=angle[:, index])
                angle[:, index] = coupled.coordinate[:, 0]
                impulse[:, index, 0] = coupled.impulse[:, 0] - coupled.impulse[:, 1]
                linear[...] = np.where((dynamic & ~coupled.no_response[:, None])[..., None], coupled.velocity, linear)
            else:
                coupled = maximal_differential.run(xquat, spin, free.inv_inertia,
                                                   (tuple(joint.body_id), *params['pairs']),
                                                   local(joint.local_axis, 3, 3), params['ratio'],
                                                   params['max_torque'], dt, active[:, index])
                impulse[:, index, 0] = coupled.impulse
            no_response[:, index] = coupled.no_response
            spin[...] = np.where((dynamic & ~coupled.no_response[:, None])[..., None], coupled.omega, spin)
            continue
        if joint.kind in ('screw', 'latch'):
            if joint.kind == 'screw':
                reference = params.get('reference', 0)
                result = maximal_screw.run(position, orientation, offsets, local(joint.local_axis, 2, 3),
                                           params['lead'], reference, angle[:, index] + reference, speeds, spins,
                                           free.inv_inertia[:, ends], free.inv_mass[:, ends], beta, dt,
                                           active[:, index])
                angle[:, index] = result.angle - reference
            else:
                result = maxcoord_latch.run(position, orientation, offsets, local(joint.local_quat, 2, 4), speeds,
                                            spins, free.inv_inertia[:, ends], free.inv_mass[:, ends],
                                            lock[:, index], beta, dt, valid=active[:, index],
                                            locked=locked[:, index], ref_pos=ref_pos[:, index],
                                            ref_quat=ref_quat[:, index])
                locked[:, index], ref_pos[:, index], ref_quat[:, index] = result.locked, result.ref_pos, result.ref_quat
            no_response[:, index] = result.no_response
            impulse[:, index, :result.impulse.shape[1]] = result.impulse
            commit = (dynamic[:, ends] & ~result.no_response[:, None])[..., None]
            linear[:, ends] = np.where(commit, result.velocity, speeds)
            spin[:, ends] = np.where(commit, result.omega, spins)
            continue
        if joint.kind not in ('ball', 'hinge', 'slider', 'fixed'):
            moved, spun, rows, inactive = _other(joint.kind, params, local, position, orientation,
                                                 offsets, joint, speeds, spins, free.inv_inertia[:, ends],
                                                 free.inv_mass[:, ends], beta, dt, active[:, index])
            no_response[:, index] = inactive
            impulse[:, index, :min(6, rows.shape[1])] = rows[:, :6]
            commit = (dynamic[:, ends] & ~inactive[:, None])[..., None]
            linear[:, ends] = np.where(commit, moved, speeds)
            spin[:, ends] = np.where(commit, spun, spins)
            continue
        if joint.kind == 'ball':
            project, geometry = maximal_ball_joint.run, ()
        elif joint.kind == 'hinge':
            project, geometry = maximal_hinge.run, (local(joint.local_axis, 2, 3),)
        elif joint.kind == 'slider':
            project, geometry = maximal_slider.run, (local(joint.local_axis, 3), local(joint.refquat, 4))
        elif joint.kind == 'fixed':
            project = maximal_fixed.run
            geometry = (local(joint.local_quat, 2, 4), local(joint.ref_pos, 3), local(joint.refquat, 4))
        else:
            raise ValueError('expected ball, hinge, slider or fixed joint')
        bias = beta if drift is None or joint.kind != 'ball' else np.zeros_like(beta)
        result = project(position, orientation, offsets, *geometry, speeds, spins,
                         free.inv_inertia[:, ends], free.inv_mass[:, ends], bias, dt, active[:, index])
        inactive = ~result.committed if joint.kind == 'slider' else result.no_response
        no_response[:, index] = inactive
        impulse[:, index, :result.impulse.shape[1]] = result.impulse
        if warmstart:
            totals[:, index] += _warm_rows(joint.kind, result, frames[:, index])
        commit = (dynamic[:, ends] & ~inactive[:, None])[..., None]
        linear[:, ends] = np.where(commit, result.velocity, speeds)
        spin[:, ends] = np.where(commit, result.omega, spins)
        axis = None
        if joint.kind in ('hinge', 'slider'):
            axis = local(joint.local_axis, 2, 3)[:, 0] if joint.kind == 'hinge' else local(joint.local_axis, 3)
        if joint.kind in ('hinge', 'slider') and 'limits' in params:
            speeds, spins = linear[:, ends], spin[:, ends]
            stop = maximal_joint_limit.run(position, orientation, offsets, speeds, spins, free.inv_inertia[:, ends],
                                           free.inv_mass[:, ends], axis, joint.kind == 'hinge', params['limits'],
                                           params.get('reference', 0), beta, dt, active[:, index])
            impulse[:, index, 5] = stop.impulse[:, 0] - stop.impulse[:, 1]
            commit = (dynamic[:, ends] & ~stop.no_response[:, None])[..., None]
            linear[:, ends] = np.where(commit, stop.velocity, speeds)
            spin[:, ends] = np.where(commit, stop.omega, spins)
        if joint.kind in ('hinge', 'slider') and params.get('latch', False):
            speeds, spins = linear[:, ends], spin[:, ends]
            hold = maximal_joint_latch.run(position, orientation, offsets, speeds, spins, free.inv_inertia[:, ends],
                                           free.inv_mass[:, ends], axis, joint.kind == 'hinge', lock[:, index],
                                           beta, dt, valid=active[:, index], was_locked=locked[:, index],
                                           target=target[:, index])
            locked[:, index], target[:, index] = hold.locked, hold.target
            impulse[:, index, 5] += hold.impulse
            commit = (dynamic[:, ends] & ~hold.no_response[:, None])[..., None]
            linear[:, ends] = np.where(commit, hold.velocity, speeds)
            spin[:, ends] = np.where(commit, hold.omega, spins)

    for index, joint in enumerate(joints):
        params = dict(joint.params)
        if joint.kind != 'ball' or params.keys().isdisjoint(('cone', 'limits')):
            continue
        ends = np.asarray(joint.body_id)
        spins = spin[:, ends]
        extra = {'iterations': params['iterations']} if 'iterations' in params else {}
        limit = maximal_swing_twist_limits.solve(xquat[:, ends], local(params.get('local_frame', (1, 0, 0, 0)), 2, 4),
                                                 spins, free.inv_inertia[:, ends], params.get('cone', np.pi),
                                                 params.get('limits', (-np.pi, np.pi)), beta, dt, active[:, index],
                                                 **extra)
        impulse[:, index, 3:] = limit.impulse
        spin[:, ends] = np.where(dynamic[:, ends][..., None], limit.omega, spins)

    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    axis, speed = _math.normalize_with_norm(spin)
    delta = _math.axis_angle_to_quat(axis, step[:, None] * speed)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    position = xpos + step[:, None, None] * linear
    points = [index for index, joint in enumerate(joints) if joint.kind == 'ball']
    if drift is not None and points:
        rotation = _math.quat_to_mat(xquat)
        body = rotation.swapaxes(-1, -2) @ free.inv_inertia @ rotation
        mask = dynamic[..., None]
        position, orientation = drift(np.where(mask, position, xpos), np.where(mask, orientation, xquat),
                                      free.inv_mass, body, np.asarray([joints[index].body_id for index in points]),
                                      np.stack([local(joints[index].local_anchor, 2, 3) for index in points], axis=1),
                                      dt, active[:, points])
    if warmstart:
        saved = maximal_joint_warmstart.save_history(current, totals)
        after.update(history_valid=saved.joints.valid, history_frame=saved.joints.frame,
                     history_active=saved.joints.active, history_impulse=saved.impulse)
    return JointStepResult(np.where(dynamic[..., None], position, xpos),
                           np.where(dynamic[..., None], orientation, xquat), linear, spin,
                           anchors, anchor_velocity, impulse, no_response), after
