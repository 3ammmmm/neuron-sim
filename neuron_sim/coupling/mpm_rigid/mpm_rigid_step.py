"""Opt-in quadratic PIC exchange and a single generalized Euler commit.

The public route is sim.attach(ns.coupling.Options(ns.coupling.Link("mpm", "rigid", ...))) and
sim.solver('coupling'). enable() is the lower-level function: it declares the same step on a Sim
with nothing else attached and gives no solver handle.

A diverged environment does not stop the batch. An environment in which a valid particle with a positive mass
holds a NaN or an Inf in its position or velocity (:func:`diverged`), or whose bodies hold one in ``xpos``,
``xquat``, ``xipos``, ``cvel``, ``cdof`` or ``subtree_com``, is held on every device: the row keeps the state the
step reads (its particles, its material history and its versions; ``contact_version`` does not advance), and it
puts no load on its bodies (``qfrc_coupling``, ``merged_impulse`` and ``merged_moment`` zero), which take the free
Euler step. The ports the step only writes and rebuilds every step (the contact points ``point`` and
``point_velocity``, the grid scratch and the exchange's body records) carry no kept value, so a held row shows them
as zero. On cpu and simulator the operators see a finite stand-in for the row. The trainium program
(``mpm_rigid_resident.integrated``) steps the row with its own values and commits, under a per-row flag, the
values it had at the start of the step or zero (a select, so a NaN of the row does not reach its outputs). A row
whose contact points or reactions come out non-finite in the step puts no load on its bodies either; its particles
take the step, so a read shows them and :func:`diverged` names it. ``sim.solver('coupling').diverged()`` names the
row on every device and ``Sim.reset`` of the environment recovers it.
"""

import dataclasses
from collections.abc import Mapping
from copy import copy
from functools import partial

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.mpm_rigid import mpm_rigid_ports as ports
from neuron_sim.runtime import step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.rigid.core.acceleration import static as acceleration
from neuron_sim.rigid.integrators.integrate_euler import static as integrate_euler
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as rigid
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.coupling.exchange.coupling_wrench_merge.static import Source
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding, IntegratorType, make_data_class

OPERATOR = Operator(
    name="mpm_rigid_step",
    summary="Opt-in quadratic PIC exchange and a single generalized Euler commit.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "extension", "enable", "diverged", "run", "build", "build_resident"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

_FRAME = ('xpos', 'xquat', 'xipos', 'cvel', 'cdof', 'subtree_com', 'qLD', 'qLDiagInv')
_EXTRA = ('point', 'contact_version', 'point_velocity', 'qfrc_coupling', 'merged_impulse', 'merged_moment')
_PIC = tuple(name for stage in ports.STAGES for name in stage.writes)
_GENERATED = {'grid_position', 'wall_velocity', 'point', 'rigid_xpos', 'rigid_xquat', 'body_velocity', 'omega',
              'body_impulse', 'angular_impulse'}
_BASE = tuple(name for name in state.BINDING.reads + tuple(field.name for field in rigid.FIELDS)
              if name not in _GENERATED)
_MECHANICS = tuple(name for name in integrate_euler.BINDING.reads if name != 'qacc')
BINDING = Binding('mpm_rigid_step', _FRAME + _MECHANICS + _BASE + ('local_anchor',),
                  _PIC + tuple(name for name in state.CLEAR if name not in _PIC) + _EXTRA + ('qpos', 'qvel', 'time'))
_Force = make_data_class(acceleration.BINDING.reads + acceleration.BINDING.writes)
_Euler = make_data_class((*integrate_euler.BINDING.reads, 'qacc_warmstart'))
_VARIANT = __name__ + '.variant'


def extension(model):
    """Declare model-local state. Body slots follow MuJoCo order, IDs need not."""
    plan = state.build(model, 0)
    if plan.materials is not None:
        raise NotImplementedError('fiber coupling is not supported')
    if model.opt.integrator != IntegratorType.EULER or model.na or not model.nv:
        raise NotImplementedError('requires Euler, active DOFs and no activation history')
    if not plan.dimensions.nparticle:
        raise ValueError('expected positive particle capacity')
    base = ports.build(model)
    shapes = dict(local_anchor=(plan.dimensions.nplane, 3), point_velocity=(plan.dimensions.nplane, 3),
                  qfrc_coupling=('nv',), merged_impulse=('nbody', 3), merged_moment=('nbody', 3))
    extra = tuple(FieldSpec(name, shape, 'real', 'integrated', name) for name, shape in shapes.items())
    this = ops.own_module(__name__)
    for role in ('reference', 'kernel'):
        if ops.provide(BINDING.segment, role, this) is not this:
            raise ImportError(f'conflicting step adapter: {ops.label(BINDING.segment, role)}')
    return step_extension.StepExtension(BINDING, 'integrated', base.state + extra, 'mpm')


def enable(sim, values, axes, *, local_anchor):
    """Bind the MPM step-state and exchange fields; anchors are body-local, normals world-fixed.

    Contact slots persist, with contact_version naming the next interval. The
    exchange's maximal-coordinate predictions are records, not integrator inputs.
    """
    model = sim._model
    item = extension(model)
    plan = state.build(model, sim._data.nenv, sim._data.dtype)
    plan.validate({name: values[name] for name in plan.shapes}, axes)
    missing = set(_BASE) - values.keys()
    if missing:
        raise ValueError(f'missing exchange inputs: {sorted(missing)}')
    if not np.all(values['dt'] == sim._data.dtype.type(model.opt.timestep)):
        raise ValueError('MPM dt must match the rigid timestep')
    if sim._device == 'trn':
        from types import SimpleNamespace

        from neuron_sim.coupling.mpm_rigid.mpm_rigid_resident import validate_frame

        validate_frame(SimpleNamespace(**values))
        if np.any(values['contact_version'] == np.iinfo(np.int32).max):
            raise ValueError('contact version exhausted')
    step_extension.enable(sim, item, local_anchor=local_anchor, **values)


def _simulate(kernel, data, launch):
    leaf = copy(kernel)
    leaf.simulate_batch = partial(launch, kernel)
    return leaf.simulate(data)


# body fields whose non-finite value holds an environment (the rigid side of the hold rule)
_BODIES = ('xpos', 'xquat', 'xipos', 'cvel', 'cdof', 'subtree_com')
# the step outputs a held row takes as zero; it keeps the other outputs the step reads (not the rigid state) and
# shows the outputs the step only writes as zero
_LOADS = ('qfrc_coupling', 'merged_impulse', 'merged_moment')
_RIGID_STATE = ('qpos', 'qvel', 'time')


def diverged(snapshot):
    """(env,) bool: the environments in which a valid particle with a positive mass holds a NaN or an Inf in its
    position or velocity.

    ``snapshot`` is the link state (a mapping such as ``sim.solver('coupling').read()`` or
    ``step_extension.read_state(sim, 'coupling')`` returns, on trainium too) or the step batch. A mapping without
    one of the four particle fields raises KeyError.
    """
    get = snapshot.__getitem__ if isinstance(snapshot, Mapping) else (lambda name: getattr(snapshot, name))
    live = np.asarray(get('particle_valid')).astype(bool) & (np.asarray(get('particle_mass')) > 0)
    finite = (np.isfinite(get('particle_position')).all(axis=-1)
              & np.isfinite(get('particle_velocity')).all(axis=-1))
    return (live & ~finite).any(axis=1)


def _held(data):
    """(env,) bool: the rows the step holds: :func:`diverged`, or a non-finite body field of ``_BODIES``."""
    bad = diverged(data)
    for name in _BODIES:
        value = np.asarray(getattr(data, name))
        bad = bad | ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    return bad


def _fed(data, bad):
    """The batch with the rows ``bad`` replaced by a finite row (``_joined.stand_in``); the particle identities
    stay."""
    if not bad.any():
        return data
    from neuron_sim.coupling.wiring import _joined

    names = [item.name for item in dataclasses.fields(data)
             if item.name not in ('nenv', 'dtype', *state.IDENTITY)]
    return data.replace(**{name: _joined.stand_in(getattr(data, name), bad) for name in names})


def _step(model, data, launch):
    """One coupled step. Holds a diverged row (module docstring)."""
    if launch is None:
        from neuron_sim.rigid.core.acceleration import reference as force
        from neuron_sim.rigid.integrators.integrate_euler import reference as euler
    else:
        from neuron_sim.rigid.core.acceleration import kernel as force
        from neuron_sim.rigid.integrators.integrate_euler import kernel as euler

    def execute(module, batch):
        if launch is None:
            return module.run(model, batch)
        return _simulate(module.build(model), batch, launch)

    if np.any(data.contact_version == np.iinfo(np.int32).max):
        raise ValueError('contact version exhausted')
    held = _held(data)
    if held.all():
        end, impulse, moment = data, np.zeros_like(data.merged_impulse), np.zeros_like(data.merged_moment)
        coupling = np.zeros_like(data.qfrc_coupling)
    else:
        end, impulse, moment, coupling = _exchange(model, _fed(data, held), launch, held)
    # The bodies of every row take the Euler step from their own state; a held row adds no load.
    zero = np.zeros_like(data.qvel)
    rhs = _Force(data.nenv, data.dtype, data.qfrc_smooth, zero, coupling, data.qfrc_constraint,
                 np.zeros_like(data.cvel), data.xipos, data.subtree_com, data.cdof, data.qLD, data.qLDiagInv,
                 zero, zero)
    total = execute(force, rhs)
    initial = _Euler(data.nenv, data.dtype, data.qpos, data.qvel, total.qacc_smooth, data.act, data.act_dot,
                     data.time, data.M, total.qfrc_smooth, zero, zero)
    integrated = execute(euler, initial)
    result = end.replace(qpos=integrated.qpos, qvel=integrated.qvel, time=integrated.time,
                         contact_version=data.contact_version + 1, merged_impulse=impulse, merged_moment=moment,
                         qfrc_coupling=coupling)
    if not held.any():
        return result
    from neuron_sim.coupling.wiring import _joined

    # A held row keeps what the step reads (particles, material history, versions). The ports the step only
    # writes (contact points, point velocities, grid scratch, body records) carry no kept value: they show zero,
    # as do the loads, so it puts no load on its bodies.
    reads = set(BINDING.reads)
    updates = {name: _joined.keep(getattr(result, name),
                                  getattr(data, name) if name in reads and name not in _LOADS else 0, held)
               for name in BINDING.writes if name not in _RIGID_STATE}
    return result.replace(**updates)


def _exchange(model, data, launch, held):
    """The PIC chain, the merge and the projection on a batch without a held row; the rows ``held`` (finite
    stand-ins) and the rows whose contact points or reactions come out non-finite put no load on their bodies.
    Returns the chain's batch, the merged impulses and moments, and the generalized load."""
    from neuron_sim.coupling.wiring import _rigid

    if launch is None:
        from neuron_sim.coupling.exchange.coupling_generalized_load import reference as projection
        from neuron_sim.coupling.exchange.coupling_point_motion import reference as motion
        from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as merge
    else:
        from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as projection
        from neuron_sim.coupling.exchange.coupling_point_motion import kernel as motion
        from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as merge
        from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident

    bodies = np.broadcast_to(np.arange(model.nbody, dtype=np.int32), data.rigid_id.shape)
    matches = data.boundary_body_id[..., None] == data.rigid_id[:, None]
    if np.any(data.enabled & (matches.sum(axis=2) != 1)):
        raise ValueError('unknown or ambiguous boundary_body_id')
    owners = matches.argmax(axis=2).astype(np.int32)
    active = np.ones_like(data.fixed)
    options = {} if launch is None else {'launch': launch}
    identity = np.zeros_like(data.xquat)
    identity[..., 0] = 1
    spin = data.cvel[..., :3]
    roots = data.subtree_com[:, model.body_rootid]
    velocity = motion.run(np.zeros_like(roots), identity, roots, data.cvel[..., 3:], spin, bodies,
                          data.xipos, active, active, **options).point_velocity
    wall = motion.run(data.xpos, data.xquat, model.body_ipos.astype(data.dtype), velocity, spin, owners,
                      data.local_anchor, data.enabled, data.enabled, **options)
    entry = data.replace(rigid_xpos=data.xipos, rigid_xquat=data.xquat, body_velocity=velocity, omega=spin,
                         point=wall.point_position, point_velocity=wall.point_velocity)
    if model.stat.get(_VARIANT) == 'mpm_rigid_coupling':
        from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as numpy_ref
        from neuron_sim.coupling.wiring import mpm_rigid_coupling

        def variant(model, batch, binding):
            if binding is rigid.BINDING:
                return mpm_rigid_coupling.run(model, batch, entry, launch=launch)
            if launch is None:
                return (numpy_ref.rebuild if binding is rigid.REBUILD else numpy_ref.gather)(model, batch)
            return dispatch(model, batch, binding)

    if launch is None:
        if model.stat.get(_VARIANT) is None:
            end = ports.run_reference(model, entry)
        else:
            end = ports.run(model, entry, variant)
    else:
        stages = mpm_rigid_resident.build(model).steps
        kernels = {stage.name: stage.target for stage in stages}

        def dispatch(model, batch, binding):
            kernel = kernels[binding.segment]
            if binding is rigid.REBUILD:
                kernel = copy(kernel)
                kernel.output_names = kernel.writes
                kernel.writes = binding.writes
            return _simulate(kernel, batch, launch)

        end = ports.run(model, entry, dispatch if model.stat.get(_VARIANT) is None else variant)

    start = np.zeros_like(data.dt)
    source = Source('mpm', data.boundary_id, owners, wall.point_valid, start[:, None], data.dt[:, None],
                    entry.point, end.reaction)
    # a held row, or one whose contact points or reactions came out non-finite, puts no load on its bodies
    quiet = held | _rigid.blown(source)
    inputs = (data.xipos, data.fixed, start, data.dt, (_rigid.quiet(source, quiet),))
    if launch is None:
        loads = merge.run(*inputs)
    else:
        topology, packed = merge.bind(*inputs)
        loads = merge.unpack(_simulate(merge.build(topology), packed, launch), topology)
    args = (model, data.cdof, data.subtree_com, bodies, data.rigid_id, loads.body_impulse,
            loads.angular_impulse, data.xipos, data.dt, active, data.fixed)
    if launch is None:
        projected = projection.run(*args)
    else:
        packed = projection.pack(*args)
        projected = projection.unpack(_simulate(projection.build(model, model.nbody), packed, launch))
    coupling = projected.qfrc_coupling
    if quiet.any():
        coupling = np.where(quiet[:, None], np.zeros((), coupling.dtype), coupling)
    return end, loads.body_impulse, loads.angular_impulse, coupling


def run(model, data):
    return _step(model, data, None)


def build(model, G=1):
    from neuron_sim.runtime import conv as _conv

    if G != 1:
        raise ValueError('quadratic PIC requires G=1')
    return _conv.LocalPlan(partial(_step, model))


def build_resident(model, G=1):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident

    if G != 1:
        raise ValueError('quadratic PIC requires G=1')
    return mpm_rigid_resident.integrated(model, extension(model))
