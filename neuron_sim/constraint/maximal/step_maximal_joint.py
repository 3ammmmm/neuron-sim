"""Opt-in advance for a separate population of maximal-coordinate COM bodies.

Joint IDs index this population only, never the base model's generalized bodies.
The two populations share a clock, not poses, velocities or integration rights.
"""

from dataclasses import dataclass, field, replace
from types import ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING as PORTS
from neuron_sim.constraint.maximal.maximal_joint_step.static import Joint, Sweep
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_maximal_joint",
    summary="Opt-in advance for a separate population of maximal-coordinate bodies.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "MaximalJointAdvance", "resident_extension", "extension", "enable", "set_inputs",
          "read_state", "run", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

_INPUTS = tuple(name for name in PORTS.reads if name not in ('joints', 'dt'))
_MASKS = ('active', 'fixed', 'kinematic', 'no_response', 'lock')
_UPDATES = {'force', 'torque', 'gravity', 'beta', 'active', 'fixed', 'kinematic', 'lock'}
# per-joint state of the stateful joints and the warm start: name -> (shape after the joint axis, kind)
_STATE = {'lock': ((), 'bool'), 'locked': ((), 'bool'), 'latch_ref_pos': ((3,), 'real'),
          'latch_ref_quat': ((4,), 'real'), 'latch_target': ((), 'real'), 'angle': ((), 'real'),
          'history_valid': ((), 'bool'), 'history_frame': ((3, 3), 'real'), 'history_active': ((6,), 'bool'),
          'history_impulse': ((6,), 'real')}


_BASE = ('ball', 'hinge', 'slider', 'fixed')
_BOOL, _BODY, _PAIRS = 'bool', 'body', 'pairs'
_STOPS = {'limits': ((2,), False, 'maximal_joint_limit'), 'reference': ((), ('limits',)),
          'latch': ((_BOOL, ()), False, 'maximal_joint_latch')}
# kind: (operator, Joint geometry fields and their shapes,
#        params: name -> (shape | int | (_BOOL, shape) | (_BODY, shape) | (_PAIRS, shape), required
#                         [, operator it switches on]))
# required is True, False, or the params of which one must be given with it
_KINDS = {
    'ball': ('maximal_ball_joint', {}, {
        'cone': ((), False, 'maximal_swing_twist_limits'), 'limits': ((2,), False, 'maximal_swing_twist_limits'),
        'local_frame': ((2, 4), ('cone', 'limits')), 'iterations': (int, ('cone', 'limits'))}),
    'hinge': ('maximal_hinge', {'local_axis': (2, 3)}, dict(_STOPS)),
    'slider': ('maximal_slider', {'local_axis': (3,), 'refquat': (4,)}, dict(_STOPS)),
    'fixed': ('maximal_fixed', {'local_quat': (2, 4), 'ref_pos': (3,), 'refquat': (4,)}, {}),
    'point_line': ('max_point_line', {'local_axis': (3,)}, {}),
    'point_plane': ('max_point_plane', {}, {'local_normal': ((3,), True)}),
    'cylindrical': ('maximal_cylindrical', {'local_axis': (2, 3)}, {}),
    'universal': ('maximal_universal_joint', {'local_axis': (2, 3)}, {
        'limits': ((2, 2), False, 'max_universal_limits'), 'reference': ((2,), ('limits',)),
        'iterations': (int, ('limits',)), 'local_zero': ((2, 3), ('limits',))}),
    'bushing': ('maximal_bushing', {'local_quat': (2, 4)}, {'stiffness': ((6, 6), True),
                                                            'damping': ((6, 6), False)}),
    'spring': ('maximal_spring_link', {}, {'rest_length': ((), True), 'stiffness': ((), True),
                                           'damping': ((), False), 'tension_only': ((_BOOL, ()), False)}),
    'gear': ('maximal_gear_joint', {'local_axis': (2, 3)}, {
        'pair': ((_BODY, (2,)), True), 'hinge': ((_BOOL, (2,)), True), 'ratio': ((), True),
        'reference': ((), False), 'pair_anchor': ((2, 3), False)}),
    'planar': ('maximal_planar', {}, {'local_frame': ((2, 2, 3), True)}),
    'axis': ('maximal_axis_alignment', {'local_axis': (2, 3)}, {'compliance': ((), False)}),
    'distance': ('maximal_distance', {}, {'target': ((), True), 'target_speed': ((), False),
                                          'compliance': ((), False), 'damping': ((), False),
                                          'iterations': (int, False)}),
    'clearance': ('maximal_clearance', {}, {'limits': ((2,), True), 'compliance': ((2,), False),
                                            'damping': ((2,), False)}),
    'screw': ('maximal_screw', {'local_axis': (2, 3)}, {'lead': ((), True), 'reference': ((), False)}),
    'rack': ('maximal_rack_joint', {'local_axis': (2, 3)}, {
        'pair': ((_BODY, (2,)), True), 'pitch': ((), True), 'sign': ((), False), 'reference': ((), False),
        'backlash': ((2,), False), 'pair_anchor': ((2, 3), False)}),
    'differential': ('maximal_differential', {'local_axis': (3, 3)}, {
        'pairs': ((_PAIRS, (2, 2)), True), 'ratio': ((3,), True), 'max_torque': ((), True)}),
    'latch': ('maxcoord_latch', {'local_quat': (2, 4)}, {}),
}
# the kinds a warm-started sweep replays
_WARM = ('ball', 'hinge', 'slider', 'fixed')
# method: the operator that sweeps the population
_METHODS = {'ordered': 'maximal_joint_step', 'iterated': 'maximal_mixed_joint_step',
            'wake': 'maximal_wake_solve', 'breakable': 'maximal_breakable_joint'}
# the joint kinds and params the other methods sweep, in the layout of _KINDS
_MOTORS = {'limits': ((2,), False), 'reference': ((), False), 'target_speed': ((), False),
           'max_force': ((), False)}
_MIXED = {'ball': ('maximal_ball_joint', {}, {}),
          'hinge': ('maximal_hinge', {'local_axis': (2, 3)}, _MOTORS),
          'slider': ('maximal_slider', {'local_axis': (3,), 'refquat': (4,)}, _MOTORS)}
_SWEPT = {'ordered': _KINDS, 'iterated': _MIXED, 'wake': _MIXED, 'breakable': {
    'fixed': ('maximal_fixed', {'local_quat': (2, 4), 'ref_pos': (3,), 'refquat': (4,)},
              {'limits': ((2,), True), 'hold': ((2,), True)})}}
_SLEEP = {'wake': ('angular_threshold', 'linear_threshold', 'sleep_duration')}
# per-body, per-environment and per-joint state of the other methods:
# name -> (axis 'body' | 'env' | 'joint', shape after it, kind, start value)
_SWEEP_STATE = {
    'qacc_warmstart': ('body', (6,), 'real', 0), 'sleeping': ('body', (), 'bool', 0),
    'quiet_time': ('body', (), 'real', 0), 'prev_xpos': ('body', (3,), 'real', 0),
    'prev_xquat': ('body', (4,), 'real', 0), 'wake': ('body', (), 'bool', 0),
    'wake_history_key': ('joint', (4,), 'uint64', 0), 'wake_history_valid': ('joint', (), 'bool', 0),
    'wake_history_impulse': ('joint', (8,), 'real', 0),
    'break_step': ('env', (), 'real', 0), 'break_time': ('env', (), 'real', 0),
    'break_warm': ('joint', (6,), 'real', 0), 'break_duration': ('joint', (2,), 'real', 0),
    'break_first_step': ('joint', (), 'real', -1), 'break_first_time': ('joint', (), 'real', -1),
    'break_first_load': ('joint', (2,), 'real', 0), 'break_cause': ('joint', (2,), 'bool', 0),
    'just_broken': ('joint', (), 'bool', 0)}
_METHOD_STATE = {
    'wake': ('qacc_warmstart', 'sleeping', 'quiet_time', 'prev_xpos', 'prev_xquat', 'wake', 'wake_history_key',
             'wake_history_valid', 'wake_history_impulse'),
    'breakable': ('break_step', 'break_time', 'break_warm', 'break_duration', 'break_first_step',
                  'break_first_time', 'break_first_load', 'break_cause', 'just_broken')}


def _port(name):
    return 'maximal_' + name


BINDING = Binding('step_maximal_joint', tuple(map(_port, _INPUTS)), tuple(map(_port, PORTS.writes)))
_RESIDENT = Binding('step_maximal_joint_resident', tuple(map(_port, PORTS.reads)), BINDING.writes)


@dataclass(frozen=True, kw_only=True)
class MaximalJointAdvance(step_extension.StepExtension):
    joints: tuple[Joint, ...]
    sweep: Sweep = Sweep(())


@dataclass(frozen=True, kw_only=True)
class _ResidentAdvance(MaximalJointAdvance):
    kernel: object = field(compare=False, repr=False)


def _build_resident(model, G=1):
    kernel = _advance(model).kernel
    if G != kernel.G:
        raise ValueError('unexpected resident batch width')
    return kernel


_device_module = ModuleType(ops.label(_RESIDENT.segment, 'kernel'))
_device_module.BINDING = _RESIDENT
_device_module.build = _build_resident


def _operator(joint):
    """Name the operator a joint switches on: the one its params select, else its kind's."""
    operator, _, table = _KINDS[joint.kind]
    switched = (table[name][2] for name, _ in joint.params if name in table and len(table[name]) > 2)
    return next(switched, operator)


def _device(item, program):
    """Refuse what the device program of the maximal joint step does not contain."""
    if item.sweep != Sweep(()):
        operator = _METHODS[item.sweep.method]
        if item.sweep.method == 'ordered' and item.sweep.warmstart:
            operator = 'maximal_joint_warmstart'
        if item.sweep.drift is not None:
            operator = 'pgs_loop_drift'
        raise NotImplementedError(f'{operator}: sweep {item.sweep!r} is not in {program}')
    for joint in item.joints:
        if joint.kind not in _BASE or joint.params:
            raise NotImplementedError(f'{_operator(joint)}: joint kind {joint.kind!r} with params '
                                      f'{dict(joint.params)!r} is not in {program}')


def resident_extension(model, item, nenv):
    """Return the public trn declaration and initial-only ports for a batch.

    Raises NotImplementedError for a population without joints: the resident program's
    joint ports have one row per joint, so free motion alone runs on "cpu" and "simulator".
    """
    _device(item, 'the resident maximal joint program')
    if not item.joints:
        raise NotImplementedError('maximal_free_motion: a maximal population without joints is not in the '
                                  'resident maximal joint program; use device "cpu" or "simulator"')
    from neuron_sim.constraint.maximal import maximal_joint_resident

    model = step_extension.with_extensions(model, item)
    program = maximal_joint_resident.build(model)
    leaf, = program.steps
    reads = tuple(leaf.inputs[name] for name in leaf.kernel.input_names)
    writes = leaf.kernel.output_names
    if (reads, writes) != (_RESIDENT.reads, _RESIDENT.writes) or leaf.outputs != program.commits:
        raise ValueError('unexpected maximal joint resident port order')
    constants = maximal_joint_resident.constants(model, nenv)
    specs = tuple(FieldSpec(name, value.shape[1:], 'real', 'advance', name) for name, value in constants.items())
    kernel = replace(leaf.kernel, segment=_RESIDENT.segment, reads=reads, writes=writes)
    resident = _ResidentAdvance(_RESIDENT, item.phase, item.state + specs, item.exclusive,
                                joints=item.joints, sweep=item.sweep, kernel=kernel)
    if ops.provide(_RESIDENT.segment, 'kernel', _device_module) is not _device_module:
        raise ImportError(f'conflicting step adapter: {_device_module.__name__}')
    return resident, constants


def _enable_resident(sim, item, arrays):
    resident, constants = resident_extension(sim._model, item, sim._data.nenv)
    step_extension.enable(sim, resident, **arrays, **constants)
    sim._data.spare['external'].intersection_update(map(_port, _UPDATES))


def _frozen(value):
    return value.item() if value.ndim == 0 else tuple(map(_frozen, value))


def _joint(joint, nbody, kinds=_KINDS):
    ends = np.asarray(joint.body_id)
    if (ends.shape != (2,) or ends.dtype.kind not in 'iu' or ends[0] == ends[1]
            or np.any(ends < 0) or np.any(ends >= nbody)):
        raise ValueError('expected two distinct in-range integer body IDs')
    if joint.kind not in kinds:
        raise ValueError('unknown joint kind')
    _, frames, table = kinds[joint.kind]

    def geometry(name, *shape):
        value = np.broadcast_to(np.asarray(getattr(joint, name), float), shape)
        if not np.isfinite(value).all():
            raise ValueError(f'nonfinite {name}')
        return tuple(map(tuple, value)) if value.ndim == 2 else tuple(value)

    fields = {name: geometry(name, *shape) for name, shape in frames.items()}
    given = dict(joint.params)
    unknown = sorted(set(given) - set(table))
    if unknown:
        raise ValueError(f'{joint.kind} joint: unknown params {", ".join(unknown)}; '
                         f'expected {", ".join(table) or "none"}')
    missing = sorted(name for name, (_, required, *_) in table.items() if required is True and name not in given)
    if missing:
        raise ValueError(f'{joint.kind} joint: params {", ".join(missing)} are required')
    for name in given:
        needs = table[name][1]
        if isinstance(needs, tuple) and given.keys().isdisjoint(needs):
            raise ValueError(f'{joint.kind} joint: param {name} needs {" or ".join(needs)}')
    params = {}
    for name, value in given.items():
        shape = table[name][0]
        if isinstance(shape, tuple) and shape and shape[0] == _BOOL:
            flags = np.broadcast_to(np.asarray(value), shape[1])
            if flags.dtype != np.bool_:
                raise ValueError(f'{joint.kind} joint: {name} must be boolean')
            params[name] = _frozen(flags)
            continue
        if isinstance(shape, tuple) and shape and shape[0] == _BODY:
            ids = np.asarray(value)
            if (ids.shape != shape[1] or ids.dtype.kind not in 'iu' or len(set(ids.tolist())) != ids.size
                    or np.any(ids < 0) or np.any(ids >= nbody)):
                raise ValueError(f'{joint.kind} joint: {name} must be distinct in-range integer body IDs')
            params[name] = _frozen(ids.astype(int))
            continue
        if isinstance(shape, tuple) and shape and shape[0] == _PAIRS:
            ids = np.asarray(value)
            if (ids.shape != shape[1] or ids.dtype.kind not in 'iu' or np.any(ids[..., 0] == ids[..., 1])
                    or np.any(ids < 0) or np.any(ids >= nbody)):
                raise ValueError(f'{joint.kind} joint: {name} must be pairs of distinct in-range integer body IDs')
            params[name] = _frozen(ids.astype(int))
            continue
        if shape is int:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f'{joint.kind} joint: {name} must be a positive integer')
            params[name] = int(value)
            continue
        array = np.broadcast_to(np.asarray(value, float), shape)
        if not np.isfinite(array).all():
            raise ValueError(f'{joint.kind} joint: nonfinite {name}')
        params[name] = _frozen(array)
    return Joint(joint.kind, tuple(map(int, ends)), geometry('local_anchor', 2, 3), **fields,
                 params=tuple(sorted(params.items())))


def _sweep(joints):
    sweep = joints if isinstance(joints, Sweep) else Sweep(tuple(joints))
    if sweep.method not in _METHODS:
        raise ValueError(f'unknown sweep method {sweep.method!r}; expected {", ".join(_METHODS)}')
    count = sweep.iterations
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError('sweep iterations must be a positive integer')
    if not isinstance(sweep.warmstart, (bool, np.bool_)):
        raise TypeError('sweep warmstart must be a bool')
    sleep = dict(sweep.sleep)
    expected = _SLEEP.get(sweep.method, ())
    if tuple(sorted(sleep)) != expected:
        raise ValueError(f'Sweep(method={sweep.method!r}) takes sleep thresholds {", ".join(expected) or "none"}; '
                         f'got {", ".join(sorted(sleep)) or "none"}')
    for name, value in sleep.items():
        if isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f'sweep sleep threshold {name} must be a finite number')
    settings = Sweep((), sweep.method, int(count), bool(sweep.warmstart),
                     tuple((name, float(value)) for name, value in sorted(sleep.items())), _drift(sweep))
    if settings.method == 'ordered':
        if replace(settings, warmstart=False, drift=None) != Sweep(()):
            raise ValueError("the ordered sweep takes no iterations or sleep thresholds")
    elif settings.warmstart:
        raise ValueError(f'{_METHODS[settings.method]}: Sweep(method={settings.method!r}) takes no warmstart; '
                         "warm starting is for the 'ordered' sweep")
    if settings.drift is not None and not any(getattr(joint, 'kind', None) == 'ball' for joint in sweep.joints):
        raise ValueError('pgs_loop_drift: Sweep(drift=...) corrects the drift of ball joints; the sweep has none')
    for joint in sweep.joints:
        if settings.method != 'ordered' and joint.kind not in _SWEPT[settings.method]:
            raise ValueError(f'{_METHODS[settings.method]}: Sweep(method={settings.method!r}) sweeps '
                             f'{", ".join(_SWEPT[settings.method])} joints, not {joint.kind!r}')
    return sweep.joints, settings


def _drift(sweep):
    """The checked ``Sweep.drift``: None or ``ops.Use('pgs_loop_drift', beta=, max_speed=, iterations=)``."""
    drift = sweep.drift
    if drift is None:
        return None
    if not isinstance(drift, ops.Use) or ops.get(drift.name).name != 'pgs_loop_drift':
        raise TypeError("sweep drift is None or ops.Use('pgs_loop_drift', beta=..., max_speed=..., iterations=...)")
    if sweep.method != 'ordered':
        raise ValueError(f"pgs_loop_drift: Sweep(drift=...) replaces the drift term of the 'ordered' sweep, "
                         f"not of {sweep.method!r}")
    settings = drift.options()
    if sorted(settings) != ['beta', 'iterations', 'max_speed']:
        raise ValueError(f'pgs_loop_drift: Sweep(drift=...) takes beta, max_speed and iterations; '
                         f'got {", ".join(sorted(settings)) or "none"}')
    iterations = settings['iterations']
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('pgs_loop_drift: iterations must be a nonnegative integer')
    if not settings['beta'] >= 0 or not settings['max_speed'] >= 0:
        raise ValueError('pgs_loop_drift: beta and max_speed must be nonnegative')
    return ops.Use('pgs_loop_drift', beta=float(settings['beta']), max_speed=float(settings['max_speed']),
                   iterations=int(iterations))


def _correction(drift):
    """The drift hook of maximal_joint_step.advance that runs pgs_loop_drift with the sweep's constants."""
    settings = drift.options()

    def correct(xpos, xquat, inv_mass, inv_inertia, body_id, local_anchor, dt, valid):
        still = np.zeros_like(xpos)
        result = ops.reference('pgs_loop_drift')(xpos, xquat, still, still.copy(), inv_mass, inv_inertia, body_id,
                                                  local_anchor, dt, settings['beta'], settings['max_speed'],
                                                  settings['iterations'], valid=valid)
        return result.xpos, result.xquat

    return correct


def _state(topology, settings):
    """The state the stateful joints, the warm start and the sweep method of this population carry."""
    names = set()
    for joint in topology:
        params = dict(joint.params)
        if joint.kind == 'latch':
            names.update(('lock', 'locked', 'latch_ref_pos', 'latch_ref_quat'))
        if params.get('latch', False):
            names.update(('lock', 'locked', 'latch_target'))
        if joint.kind in ('screw', 'rack'):
            names.add('angle')
        if settings.warmstart and (joint.kind not in _WARM or joint.params):
            raise NotImplementedError(f'maximal_joint_warmstart: joint kind {joint.kind!r} with params '
                                      f'{dict(joint.params)!r} has no warm-start rows; Sweep(warmstart=True) '
                                      f'replays {", ".join(_WARM)} joints without params')
    if settings.warmstart:
        names.update(name for name in _STATE if name.startswith('history_'))
    return tuple(name for name in _STATE if name in names) + _METHOD_STATE.get(settings.method, ())


def _carried(nbody, joints):
    """The state fields (without the ``maximal_`` prefix) a population of ``joints`` feeds back between steps.

    Empty for a stateless sweep; the per-step ``lock`` command is not carried state.
    """
    joints, settings = _sweep(joints)
    topology = tuple(_joint(joint, nbody, _SWEPT[settings.method]) for joint in joints)
    return tuple(name for name in _state(topology, settings) if name != 'lock')


def _spec(name, count, nbody):
    """The FieldSpec of one state field of the joints, the sweep or the bodies."""
    if name in _STATE:
        tail, kind = _STATE[name]
        return FieldSpec(_port(name), (count, *tail), kind, 'advance', _port(name))
    axis, tail, kind, zero = _SWEEP_STATE[name]
    shape = {'body': (nbody,), 'env': (), 'joint': (count,)}[axis] + tail
    return FieldSpec(_port(name), shape, kind, 'advance', _port(name), zero=zero)


def extension(nbody, joints):
    """Freeze ordered frames and expose this dual adapter under its reference and kernel roles.

    Only code is shared: topology belongs to the declaration, arrays to the batch.
    """
    if isinstance(nbody, bool) or not isinstance(nbody, (int, np.integer)) or nbody < 1:
        raise ValueError('expected a positive body count')
    joints, settings = _sweep(joints)
    topology = tuple(_joint(joint, nbody, _SWEPT[settings.method]) for joint in joints)
    count = len(topology)
    shapes = dict.fromkeys(('xpos', 'velocity', 'omega', 'force', 'torque'), (nbody, 3))
    shapes.update(xquat=(nbody, 4), mass=(nbody,), inertia=(nbody, 3, 3), gravity=(3,), beta=(),
                  fixed=(nbody,), kinematic=(nbody,), active=(count,), anchors=(count, 2, 3),
                  anchor_velocity=(count, 2, 3), impulse=(count, 6), no_response=(count,))
    specs = tuple(FieldSpec(_port(name), shape, 'bool' if name in _MASKS else 'real',
                            'advance', _port(name), zero=int(name == 'active'))
                  for name, shape in shapes.items())
    state = _state(topology, settings)
    specs += tuple(_spec(name, count, nbody) for name in state)
    this = ops.own_module(__name__)
    for role in ('reference', 'kernel'):
        if ops.provide(BINDING.segment, role, this) is not this:
            raise ImportError(f'conflicting step adapter: {ops.label(BINDING.segment, role)}')
    if not state:
        return MaximalJointAdvance(BINDING, 'advance', specs, 'maximal_rigid_body', joints=topology, sweep=settings)
    carried = tuple(_port(name) for name in state if name != 'lock')
    binding = Binding(BINDING.segment, BINDING.reads + tuple(map(_port, state)), BINDING.writes + carried)
    return MaximalJointAdvance(binding, 'advance', specs, 'maximal_rigid_body', joints=topology, sweep=settings,
                               implementation=plan.Implementation(binding, run, build))


def _arrays(data, item, values):
    shapes = {spec.name: (data.nenv, *spec.shape) for spec in item.state}
    arrays = {}
    for name, value in values.items():
        if name in _MASKS and np.asarray(value).dtype != np.bool_:
            raise TypeError(f'{name} must be boolean')
        array = np.asarray(value, dtype=bool if name in _MASKS else data.dtype)
        arrays[_port(name)] = np.broadcast_to(array, shapes[_port(name)])
    return arrays


def enable(sim, *, xpos, xquat, velocity, omega, mass, inertia, joints, beta,
           force=0., torque=0., gravity=None, active=True, fixed=False, kinematic=False):
    """Initialize from maximal joint step inputs; dt always follows the formal integrator."""
    if np.ndim(xpos) != 3 or np.shape(xpos)[::2] != (sim._data.nenv, 3):
        raise ValueError('expected xpos[environment, body, 3]')
    item = extension(np.shape(xpos)[1], joints)
    if gravity is None:
        gravity = sim._model.opt.gravity
    arrays = _arrays(sim._data, item, dict(xpos=xpos, xquat=xquat, velocity=velocity, omega=omega,
                     mass=mass, inertia=inertia, force=force, torque=torque, gravity=gravity,
                     beta=beta, active=active, fixed=fixed, kinematic=kinematic))
    if not (arrays[_port('mass')] >= 0).all():
        raise ValueError('expected nonnegative mass')
    if sim._adapter:
        _enable_resident(sim, item, arrays)
    else:
        step_extension.enable(sim, item, **arrays)


def _advance(model):
    return next(item for item in step_extension.declarations(model) if isinstance(item, MaximalJointAdvance))


def set_inputs(sim, **values):
    """Replace loads or masks between frames, never the committed COM state."""
    if values.keys() - _UPDATES:
        raise ValueError('expected loads, beta or masks')
    item = _advance(sim._model)
    if 'lock' in values and _port('lock') not in {spec.name for spec in item.state}:
        raise ValueError("lock needs a Joint('latch') or a hinge or slider joint with params latch=True")
    arrays = _arrays(sim._data, item, values)
    if sim._adapter:
        sim.write(**arrays)
        return
    sim._data = sim._data.replace(**{name: value.copy() for name, value in arrays.items()})


def read_state(sim):
    """Return a detached snapshot using maximal joint step port names."""
    if sim._adapter:
        names = tuple(dict.fromkeys(BINDING.reads + BINDING.writes))
        return {name.removeprefix('maximal_'): value for name, value in sim.read(*names).items()}
    return {spec.name.removeprefix('maximal_'): getattr(sim._data, spec.name).copy()
            for spec in _advance(sim._model).state}


def _dispatch(model, data, implementation, **options):
    inputs = {name: getattr(data, _port(name)) for name in _INPUTS}
    result = implementation(**inputs, joints=_advance(model).joints, dt=model.opt.timestep, **options)
    return data.replace(**dict(zip(BINDING.writes, result, strict=True)))


def _anchors(inputs, joints):
    """Physical anchor positions and speeds of every joint at the input pose and speeds."""
    from neuron_sim.primitives.vector_math import reference as _math

    xpos, xquat, velocity, omega = (inputs[name] for name in ('xpos', 'xquat', 'velocity', 'omega'))
    nenv = len(xpos)
    anchors = np.empty((nenv, len(joints), 2, 3), xpos.dtype)
    speeds = np.empty_like(anchors)
    for index, joint in enumerate(joints):
        ends = np.asarray(joint.body_id)
        arms = _math.rotate(np.broadcast_to(np.asarray(joint.local_anchor, xpos.dtype), (nenv, 2, 3)), xquat[:, ends])
        anchors[:, index] = xpos[:, ends] + arms
        speeds[:, index] = velocity[:, ends] + np.cross(omega[:, ends], arms)
    return anchors, speeds


def _mixed(joints, active):
    """The joints as maximal_mixed_joint_step records, valid from the active mask (env, joint)."""
    from neuron_sim.constraint.maximal.maximal_mixed_joint_step import reference as maximal_mixed_joint_step

    records = []
    for index, joint in enumerate(joints):
        params = dict(joint.params)
        records.append(maximal_mixed_joint_step.Joint(
            joint.kind, joint.body_id, joint.local_anchor, active[:, index], joint.local_axis, joint.refquat,
            params.get('limits', (-np.inf, np.inf)), params.get('reference', 0), params.get('target_speed', 0),
            params.get('max_force', 0)))
    return tuple(records)


def _ordered(inputs, item, dt, state):
    from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step

    drift = None if item.sweep.drift is None else _correction(item.sweep.drift)
    return maximal_joint_step.advance(**inputs, joints=item.joints, dt=dt, warmstart=item.sweep.warmstart,
                                      state=state, drift=drift)


def _iterated(inputs, item, dt, state):
    """maximal_mixed_joint_step on the ports; impulse slots 0 to 2: motor, lower and upper stop totals."""
    from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step
    from neuron_sim.constraint.maximal.maximal_mixed_joint_step import reference as maximal_mixed_joint_step

    values = dict(inputs)
    active = values.pop('active')
    result = maximal_mixed_joint_step.run(**values, dt=dt, joints=_mixed(item.joints, active),
                                          iterations=item.sweep.iterations)
    impulse = np.zeros((*active.shape, 6), inputs['xpos'].dtype)
    impulse[..., 0] = result.motor_impulse[:, -1]
    impulse[..., 1:3] = result.limit_impulse[:, -1]
    return maximal_joint_step.JointStepResult(result.xpos, result.xquat, result.velocity, result.omega,
                                              *_anchors(inputs, item.joints), impulse,
                                              result.no_response[:, -1]), {}


def _wake(inputs, item, dt, state):
    """maximal_wake_solve on the ports and the carried sleep state and joint history.

    A zero prev_xquat (the start, a reset) means no previous frame: the input pose stands in for it.
    The impulse port holds the five projection rows and lower minus upper stop; the history keeps all eight.
    """
    from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step
    from neuron_sim.constraint.maximal.maximal_wake_solve import reference as maximal_wake_solve
    from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit

    xpos, xquat = inputs['xpos'], inputs['xquat']
    previous = np.any(state['prev_xquat'] != 0, axis=-1)[..., None]
    history = maximal_wake_solve.History(state['wake_history_key'].astype(np.int64), state['wake_history_valid'],
                                         state['wake_history_impulse'])
    body = sleep_commit.SleepState(xpos, xquat, np.concatenate((inputs['velocity'], inputs['omega']), axis=-1),
                                   state['qacc_warmstart'], state['sleeping'])
    result = maximal_wake_solve.run(
        body, state['quiet_time'], np.where(previous, state['prev_xpos'], xpos),
        np.where(previous, state['prev_xquat'], xquat), inputs['mass'], inputs['inertia'], inputs['force'],
        inputs['torque'], inputs['gravity'], dt, _mixed(item.joints, inputs['active']),
        np.arange(len(item.joints)), inputs['beta'], item.sweep.iterations, **dict(item.sweep.sleep),
        fixed=inputs['fixed'], kinematic=inputs['kinematic'], history=history)
    rows = result.impulse
    impulse = np.concatenate((rows[..., :5], rows[..., 5:6] - rows[..., 6:7]), axis=-1)
    after = result.state
    carried = dict(qacc_warmstart=after.qacc_warmstart, sleeping=after.sleeping, quiet_time=result.quiet_time,
                   prev_xpos=xpos, prev_xquat=xquat, wake=result.wake, wake_history_key=result.history.key,
                   wake_history_valid=result.history.valid, wake_history_impulse=result.history.impulse)
    return maximal_joint_step.JointStepResult(after.xpos, after.xquat, after.qvel[..., :3], after.qvel[..., 3:],
                                              *_anchors(inputs, item.joints), impulse,
                                              result.no_response), carried


def _breakable(inputs, item, dt, state):
    """maximal_breakable_joint on the ports and the carried failure clocks; no_response is not active.

    The step counter is per environment (environments reset on their own) and enters as a column.
    """
    from neuron_sim.constraint.maximal.maximal_breakable_joint import reference as maximal_breakable_joint
    from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step

    nenv, count = inputs['active'].shape
    dtype = inputs['xpos'].dtype

    def frames(name, *shape):
        values = np.asarray([getattr(joint, name) for joint in item.joints], dtype).reshape(count, *shape)
        return np.broadcast_to(values, (nenv, count, *shape))

    def params(name):
        return np.asarray([dict(joint.params)[name] for joint in item.joints], dtype).reshape(count, 2)

    clocks = maximal_breakable_joint.BreakState(
        state['break_step'].astype(np.int64)[:, None], state['break_time'], state['break_warm'],
        state['break_duration'], state['break_first_step'].astype(np.int64), state['break_first_time'],
        state['break_first_load'], state['break_cause'])
    body_id = np.asarray([joint.body_id for joint in item.joints], int).reshape(count, 2)
    result = maximal_breakable_joint.run(
        inputs['xpos'], inputs['xquat'], inputs['velocity'], inputs['omega'], inputs['mass'], inputs['inertia'],
        inputs['force'], inputs['torque'], inputs['gravity'], dt, body_id, frames('local_anchor', 2, 3),
        frames('local_quat', 2, 4), frames('ref_pos', 3), frames('refquat', 4), params('limits'), params('hold'),
        state=clocks, beta=inputs['beta'][:, None], valid=inputs['active'], iterations=item.sweep.iterations,
        fixed=inputs['fixed'], kinematic=inputs['kinematic'])
    after = result.state
    carried = dict(break_step=after.step[:, 0], break_time=after.time, break_warm=after.warm,
                   break_duration=after.duration, break_first_step=after.first_step,
                   break_first_time=after.first_time, break_first_load=after.first_load, break_cause=after.cause,
                   just_broken=result.just_broken)
    return maximal_joint_step.JointStepResult(result.xpos, result.xquat, result.velocity, result.omega,
                                              *_anchors(inputs, item.joints), result.impulse,
                                              ~result.active), carried


_SWEEPS = {'ordered': _ordered, 'iterated': _iterated, 'wake': _wake, 'breakable': _breakable}


def run(model, data):
    from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step

    item = _advance(model)
    names = tuple(name.removeprefix('maximal_') for name in item.binding.reads[len(BINDING.reads):])
    if not names and item.sweep.method == 'ordered' and item.sweep.drift is None:
        return _dispatch(model, data, maximal_joint_step.run)
    inputs = {name: getattr(data, _port(name)) for name in _INPUTS}
    result, carried = _SWEEPS[item.sweep.method](inputs, item, model.opt.timestep,
                                                 {name: getattr(data, _port(name)) for name in names})
    updates = dict(zip(BINDING.writes, result, strict=True))
    for port in item.binding.writes[len(BINDING.writes):]:
        target = getattr(data, port)
        updates[port] = np.asarray(carried[port.removeprefix('maximal_')], dtype=target.dtype).reshape(target.shape)
    return data.replace(**updates)


def build(model, G=1):
    _device(_advance(model), 'the maximal joint step kernel')
    from neuron_sim.constraint.maximal.maximal_joint_step import kernel as maximal_joint_step
    from neuron_sim.runtime import conv as _conv

    def execute(data, launch):
        return _dispatch(model, data, maximal_joint_step.run, G=G, launch=launch)

    return _conv.LocalPlan(execute)
