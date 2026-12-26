"""Shared ports and ordered, environment-independent maximal joint topology."""

from dataclasses import dataclass
from typing import NamedTuple

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'maximal_joint_step',
    ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'force', 'torque', 'gravity', 'dt',
     'joints', 'beta', 'active', 'fixed', 'kinematic'),
    ('xpos', 'xquat', 'velocity', 'omega', 'anchors', 'anchor_velocity', 'impulse', 'no_response'),
)


class Joint(NamedTuple):
    """Ordered COM indices and body-local frames, without an environment axis.

    kind names the joint (ball, hinge, slider, fixed or a kind below) and
    body_id the two body indices of the population. local_anchor is (2,3).
    Hinge axes (local_axis) are (2,3), slider axis is (3,) on end 0. Fixed
    uses two local wxyz frames (local_quat) and a frame-0 reference pose
    (ref_pos, refquat); slider uses only the relative reference quaternion
    (refquat).

    Further kinds, each projected by its own operator in the same sweep:
    point_line    max_point_line: local_anchor, local_axis (3,) on end 0
    point_plane   max_point_plane: local_anchor; params local_normal (3,) on end 0
    cylindrical   maximal_cylindrical: local_anchor, local_axis (2,3)
    universal     maximal_universal_joint: local_anchor, local_axis (2,3)
    planar        maximal_planar: local_anchor; params local_frame (2,2,3)
    axis          maximal_axis_alignment: local_axis (2,3); params compliance
    distance      maximal_distance: local_anchor; params target, target_speed,
                  compliance, damping, iterations
    clearance     maximal_clearance: local_anchor; params limits (2,),
                  compliance, damping
    bushing       maximal_bushing: local_anchor, local_quat mounts; params
                  stiffness (6,6), damping (6,6); a load added before free motion
    spring        maximal_spring_link: local_anchor; params rest_length,
                  stiffness, damping, tension_only; a load added before free motion
    gear          maximal_gear_joint: body_id and local_anchor of the first
                  joint, local_axis (2,3) of both joints on their end 0; params
                  pair (second joint's bodies), hinge (2,) flags, ratio,
                  reference, pair_anchor (2,3)
    screw         maximal_screw: local_anchor, local_axis (2,3); params lead
                  (distance per turn), reference; carries its unwrapped twist
                  (state angle, kept relative to reference)
    rack          maximal_rack_joint: body_id, local_anchor and local_axis[0]
                  of the hinge, local_axis[1] the slide axis on its base;
                  params pair (slide bodies, base then tip), pitch, sign,
                  reference, backlash (2,), pair_anchor (2,3); carries its
                  unwrapped twist (state angle)
    differential  maximal_differential: body_id of the first shaft, local_axis
                  (3,3) of the three shafts on their end 0; params pairs (2,2)
                  of the second and third shafts, ratio (3,), max_torque
    latch         maxcoord_latch: local_anchor, local_quat mounts; locks the
                  two frames together while input lock is set (state locked,
                  latch_ref_pos, latch_ref_quat)

    Stops switched on by params of a base kind:
    hinge, slider maximal_joint_limit after the projection: params limits (2,),
                  reference
    universal     max_universal_limits in place of the projection: params
                  limits (2,2), reference (2,), iterations, local_zero (2,3)
    ball          maximal_swing_twist_limits after the whole sweep: params
                  cone, limits (2,) twist, local_frame (2,4), iterations
    hinge, slider maximal_joint_latch after the projection and its stops:
                  params latch=True; holds the free axis while input lock is
                  set (state locked, latch_target)
    params holds a kind's own static parameters by the operator's parameter
    names, as a mapping or (name, value) pairs.
    """

    kind: str
    body_id: tuple[int, int]
    local_anchor: object
    local_axis: object = (0, 0, 1)
    local_quat: object = ((1, 0, 0, 0), (1, 0, 0, 0))
    ref_pos: object = (0, 0, 0)
    refquat: object = (1, 0, 0, 0)
    params: object = ()


@dataclass(frozen=True)
class Sweep:
    """The joints of a maximal population and the way one step sweeps them.

    joints      the ordered Joint records.
    method      'ordered': one ordered projection sweep (maximal_joint_step).
                'iterated': maximal_mixed_joint_step, iterations rounds of
                ball, hinge and slider joints, each hinge or slider followed
                by its stops and velocity motor (params limits, reference,
                target_speed, max_force); impulse slots 0 to 2 hold the
                last-round motor, lower and upper stop totals.
                'wake': maximal_wake_solve, the same joints and params; wakes
                and puts to sleep bodies touched by moving supports, replays
                the previous step's impulses, then sweeps iterations rounds
                (state qacc_warmstart, sleeping, quiet_time, prev_xpos,
                prev_xquat, wake, wake_history_key, wake_history_valid,
                wake_history_impulse); impulse slots 0 to 4 hold the five
                projection rows, slot 5 lower minus upper stop.
                'breakable': maximal_breakable_joint, fixed joints only (params
                limits (2,) force then torque, hold (2,) seconds) that break
                for good when a load stays over its limit for hold; iterations
                rounds (state break_step, break_time, break_warm,
                break_duration, break_first_step, break_first_time,
                break_first_load, break_cause, just_broken); impulse is the
                net world six-vector on end 1.
                Methods other than 'ordered' report anchors and anchor
                velocities at the step's input pose and speeds.
    iterations  sweep rounds of the methods that iterate.
    warmstart   replay the previous step's impulses before the sweep
                (maximal_joint_warmstart; ordered sweeps of ball, hinge,
                slider and fixed joints without params; state history_*).
    sleep       sleep thresholds of the methods that put bodies to sleep, as a
                mapping or (name, value) pairs: linear_threshold,
                angular_threshold, sleep_duration for 'wake'.
    drift       None, or ``ops.Use('pgs_loop_drift', beta=..., max_speed=...,
                iterations=...)``: the ordered sweep projects ball joints
                without their beta drift term, and after the integration
                pgs_loop_drift closes the drift of their anchors with
                split pseudo velocities (physical velocities unchanged).
    """

    joints: tuple
    method: str = 'ordered'
    iterations: int = 1
    warmstart: bool = False
    sleep: object = ()
    drift: object = None
