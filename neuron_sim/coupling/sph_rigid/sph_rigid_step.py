"""Opt-in, unconstrained rigid solve with a single Cartesian SPH advance.

A diverged environment does not stop the batch. An environment in which a valid particle holds a NaN or an Inf in
its position or velocity (:func:`diverged`), or whose bodies hold one in ``xipos``, ``xquat``, ``cvel``,
``subtree_com``, ``cdof``, ``xpos`` or ``xmat``, is held on every device: the row keeps its SPH state (and the
other outputs of the SPH step) and its wall ports, its sample velocities, reactions and impulses are zero, and it
puts no load on its bodies (``qfrc_constraint`` zero), which take the step's acceleration without the liquid. On
cpu and simulator the operators see a finite stand-in for the row. The trainium program
(``sph_rigid_resident.coupled``) steps the row with its own values and commits, under a per-row flag, the values
it had at the start of the step (a select, so a NaN of the row does not reach its outputs). A row whose sample
points or reactions come out non-finite in the step puts no load on its bodies either; its liquid takes the step,
so a read shows it and :func:`diverged` names it. ``sim.solver('coupling').diverged()`` names the row on every
device and ``Sim.reset`` of the environment recovers it.
"""

import dataclasses
from collections.abc import Mapping
from types import ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import bind_sph_rigid_ports
from neuron_sim.rigid.core.acceleration import static as acceleration
from neuron_sim.sph.core import sph_step_state, step_sph_sorted
from neuron_sim.types import Binding, IntegratorType

OPERATOR = Operator(
    name="sph_rigid_step",
    summary="Enable an unconstrained rigid solve coupled to one Cartesian SPH advance per step.",
    reference=(),
    kernel=(),
    static=(),
    host=("Config", "read_state", "BINDING", "enable", "prepare", "build_resident", "diverged", "run", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

Config = step_sph.Config
read_state = step_sph.read_state
_WALL = ('sph_boundary_pos', 'sph_wall_center', 'sph_wall_vel', 'sph_wall_omega')
_INPUT = ('sph_local', 'sph_owner', 'sph_sample_id')
_OUTPUT = ('sph_sample_velocity', 'sph_sample_reaction', 'sph_impulse', 'sph_angular_impulse')
# The reads of the step. The host step (cpu and simulator) reads the body origins and orientations to keep the
# samples on the bodies when a centre-of-mass pass moves ``xipos`` (_record_local); both steps read them to hold an
# environment whose body fields are not finite (_BODIES). The resident (trainium) step also reads the SPH step
# outputs it writes, which a held environment keeps (prepare).
_RESIDENT_READS = (*step_sph.BINDING.reads, *_INPUT, 'time', 'xquat', 'cvel', *acceleration.BINDING.reads,
                   *acceleration.BINDING.writes, 'xpos', 'xmat')
BINDING = Binding('sph_rigid_step', _RESIDENT_READS,
                  (*step_sph.BINDING.writes, *_WALL, *_OUTPUT, 'qacc', 'qfrc_constraint'))


def _ids(data, count):
    return np.broadcast_to(np.arange(count, dtype=np.int32), (data.nenv, count))


def _com_pass(model):
    """True when the model declares a centre-of-mass pass (any ``ns.randomize.Options``,
    ``ns.rigid.Options(body_override=True)``): ``xipos`` then follows the per-environment record."""
    return any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
               for item in plan.declarations(model))


def _refuse_com_pass(sim):
    """Refuse the resident (trainium) step next to a centre-of-mass pass.

    The resident step places the samples from ``xipos`` and the model's centre of mass, so a drawn or
    overridden centre of mass would move the liquid's view of the body surface away from the geoms.
    """
    from neuron_sim.errors import UnsupportedSettingError

    if sim._device == 'trn' and _com_pass(sim._model):
        raise UnsupportedSettingError(
            'coupling Options.links: the sph-rigid link on device "trainium" places its boundary samples from the '
            "model's centre of mass; it cannot run with per-environment body records (any ns.randomize.Options, "
            'which declares them even with material ranges only, or ns.rigid.Options(body_override=True)); '
            'use device "cpu" or "simulator"')


def _record_local(model, data, owners):
    """``sph_local`` measured from the record centre of mass of each sample's body.

    The samples are stored relative to the model's centre of mass (``body_ipos``) and are placed from ``xipos``.
    A centre-of-mass pass publishes ``xipos = xpos + xmat @ ipos`` with the record ``ipos``; shifting each sample
    by ``body_ipos - ipos`` (body axes) keeps it at ``xpos + xmat @ (body_ipos + sph_local)``, on the geoms.
    """
    xmat = data.xmat.reshape(data.nenv, model.nbody, 3, 3)
    record = np.matvec(np.swapaxes(xmat, -1, -2), data.xipos - data.xpos)
    shift = np.asarray(model.body_ipos, data.dtype)[None] - record
    return (data.sph_local + shift[np.arange(data.nenv)[:, None], owners]).astype(data.dtype)


def _ports(model, entry, owner, samples, frame):
    if not np.all(entry.dt == entry.dtype.type(model.opt.timestep)):
        raise ValueError('SPH dt must match the rigid timestep')
    if len(entry.support) and not np.all(entry.support == entry.support[0]):
        raise ValueError('exchange requires a shared support radius')
    return bind_sph_rigid_ports(frame, boundary_id=samples, body_id=_ids(entry, model.nbody),
                                boundary_valid=entry.boundary_valid, wall_id=entry.wall_id, wall_body_id=owner)


def enable(sim, config, initial, *, boundary_local, wall_body_id, boundary_id=None):
    """Attach COM-relative samples to model body slots (zero is the world).

    The samples are measured from the model's centres of mass (``body_ipos``). With a centre-of-mass pass
    (any ``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) the host step (cpu and simulator)
    keeps them on the bodies, and the bodies respond with the drawn or overridden mass and inertia (the load
    is solved with the step's mass matrix); the resident (trainium) step refuses that pass at its first step.
    Use step_sph.write for fresh boundary pairs or particle inputs before step.
    The ordinary integrator owns all mechanical state and the clock.
    """
    solve, values = prepare(sim, config, initial, boundary_local=boundary_local, wall_body_id=wall_body_id,
                            boundary_id=boundary_id)
    step_extension.enable(sim, solve, **values)


def prepare(sim, config, initial, *, boundary_local, wall_body_id, boundary_id=None):
    """Return the same declaration and initial fields for public extension runners.

    The config is checked first: a config the link cannot run on is refused whatever the Sim holds.
    """
    model = sim._model
    if isinstance(config, step_sph_sorted.Config):
        raise ValueError('the sph-rigid link runs on the all-pairs SPH step (ns.sph.Config): it moves and reads the '
                         'boundary pairs of that step, which the cell-sorted step (ns.sph.SortedConfig, for a scene '
                         'too large for the all-pairs step) does not keep. Couple a scene the all-pairs step fits '
                         '(device cpu has no size limit there), or run the large liquid without couple=')
    if not isinstance(config, Config) or not min(config.nparticle, config.nboundary, config.nboundary_pair):
        raise ValueError('expected a Cartesian SPH config with particles, samples and pair slots')
    if not sim._data.nenv:
        raise ValueError('the sph-rigid link needs at least one environment; this Sim has nenv=0')
    if model.opt.integrator != IntegratorType.EULER or plan._constraint_slots(model, missing_solve=False)[1]:
        raise ValueError('requires unconstrained Euler dynamics')
    if not model.nv or np.any(model.body_parentid[1:] != 0) or model.nmocap:
        raise ValueError('expected independent root bodies with at least one dynamic DOF')
    if np.any(model.body_iquat[:, 1:] != 0):
        raise ValueError('exchange requires body-aligned principal axes')
    if initial.nenv != sim._data.nenv or initial.dtype != sim._data.dtype:
        raise ValueError('incompatible SPH batch')
    sph_step_state.check_layout(config, step_sph._SPECS, initial)
    if boundary_id is None:
        boundary_id = _ids(initial, config.nboundary)
    _ports(model, initial, wall_body_id, boundary_id, 0)
    samples = (config.nboundary, 3)
    bodies = (model.nbody, 3)
    shapes = (samples, (config.nwall,), (config.nboundary,), samples, samples, bodies, bodies)
    extra = tuple(FieldSpec(name, shape, 'int' if name in _INPUT[1:] else 'real', 'solve', name)
                  for name, shape in zip(_INPUT + _OUTPUT, shapes, strict=True))
    fields = tuple(step_sph._field(spec, config) for spec in step_sph._SPECS)
    solve = step_sph._Advance(BINDING, 'solve', fields + extra, exclusive='sph', config=config)
    values = {'sph_' + name: step_sph._encode(name, getattr(initial, name)) for name in sph_step_state.BINDING.reads}
    values.update(sph_local=boundary_local, sph_owner=wall_body_id, sph_sample_id=boundary_id)
    if sim._device == 'trn':
        from neuron_sim.sph.core import sph_resident

        leaf, = sph_resident.build(config).steps
        fluid = leaf.kernel
        segment = f'sph_rigid_step_{int(bool(config.npair))}{int(bool(config.capacity))}'
        # a held environment keeps the SPH step outputs and the wall ports, so the program reads them back
        reads = tuple(dict.fromkeys((*_RESIDENT_READS, *fluid.writes, *_WALL)))
        binding = Binding(segment, reads, (*fluid.writes, *_WALL, *_OUTPUT, 'qacc', 'qfrc_constraint'))
        implementation = ModuleType(ops.label(segment, 'kernel'))
        implementation.BINDING = binding
        implementation.build_resident = build_resident
        registered = ops.provide(segment, 'kernel', implementation)
        if registered.BINDING != binding or registered.build_resident is not build_resident:
            raise RuntimeError(f'conflicting implementation: {implementation.__name__}')
        solve = step_sph._Advance(binding, 'solve', fields + extra, exclusive='sph', config=config, kernel=fluid)
        return solve, values
    role = 'kernel' if sim._device == 'sim' else 'reference'
    this = ops.own_module(__name__)
    if ops.provide(BINDING.segment, role, this) is not this:
        raise RuntimeError(f'conflicting implementation: {ops.label(BINDING.segment, role)}')
    return solve, values


def build_resident(model, G=1):
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident

    if G != 1:
        raise ValueError('SPH rigid step requires G=1')
    if _com_pass(model):
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError('SPH rigid step: the resident step places its boundary samples from the '
                                      "model's centre of mass and cannot run with a centre-of-mass pass")
    advance = next(item for item in step_extension.declarations(model) if isinstance(item, step_sph._Advance))
    return sph_rigid_resident.coupled(model, advance)


def _leaf(kernel, data, launch):
    outputs = {name: np.empty_like(getattr(data, name)) for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        tiles = launch(kernel, *args)
        for name, tile in zip(kernel.output_names or kernel.writes, tiles, strict=True):
            dest = outputs[name]
            rows = dest[batch * 128:(batch + 1) * 128]
            rows[:] = tile.reshape(128, *dest.shape[1:])[:len(rows)]
    return data.replace(**outputs)


# body fields whose non-finite value holds an environment (the rigid side of the hold rule)
_BODIES = ('xipos', 'xquat', 'cvel', 'subtree_com', 'cdof', 'xpos', 'xmat')


def _getter(state):
    """A function from a link field name (``sph_pos``) to its value in ``state``: a mapping, or an object with
    attributes (the step batch, or the snapshot :func:`read_state` returns on every device), that names the SPH
    state with or without the ``sph_`` prefix."""
    if isinstance(state, Mapping):
        return lambda name: state[name] if name in state else state[name.removeprefix('sph_')]
    return lambda name: getattr(state, name) if hasattr(state, name) else getattr(state, name.removeprefix('sph_'))


def diverged(state):
    """(env,) bool: the environments in which a valid particle holds a NaN or an Inf in its position or velocity.

    ``state`` is the link state (``step_extension.read_state(sim, 'coupling')``, or the mapping
    ``sim.solver('coupling').read()`` returns, which names the SPH state without the ``sph_`` prefix), the
    snapshot :func:`read_state` returns (``valid``, ``pos``, ``vel``; on trainium too) or the step batch.
    """
    get = _getter(state)
    valid = np.asarray(get('sph_valid')).astype(bool)
    finite = np.isfinite(get('sph_pos')).all(axis=-1) & np.isfinite(get('sph_vel')).all(axis=-1)
    return (valid & ~finite).any(axis=1)


def _held(data):
    """(env,) bool: the rows the step holds: :func:`diverged`, or a non-finite body field of ``_BODIES``."""
    bad = diverged(data)
    for name in _BODIES:
        value = np.asarray(getattr(data, name))
        bad = bad | ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    return bad


def _fed(data, bad):
    """The batch with the rows ``bad`` replaced by a finite row (``_joined.stand_in``)."""
    if not bad.any():
        return data
    from neuron_sim.coupling.wiring import _joined

    names = [item.name for item in dataclasses.fields(data) if item.name not in ('nenv', 'dtype')]
    return data.replace(**{name: _joined.stand_in(getattr(data, name), bad) for name in names})


def _step(model, data, launch=None, fluid=None):
    """One coupled step. Holds a diverged row (module docstring)."""
    if not data.nenv:
        return data
    if launch is None:
        from neuron_sim.rigid.core.acceleration import reference as dynamics
    else:
        from neuron_sim.rigid.core.acceleration import kernel as dynamics

    held = _held(data)
    if held.all():
        advanced, coupling = data, np.zeros_like(data.qfrc_applied)
        outputs = {name: np.zeros_like(getattr(data, name)) for name in _OUTPUT}
    else:
        advanced, coupling, outputs = _exchange(model, _fed(data, held), launch, fluid, held)
    # The bodies of every row take the step's acceleration from their own state; a held row adds no load.
    solve = data.replace(qfrc_passive=data.qfrc_smooth, qfrc_bias=np.zeros_like(data.qfrc_bias),
                         qfrc_applied=coupling, qfrc_actuator=np.zeros_like(data.qfrc_actuator),
                         xfrc_applied=np.zeros_like(data.xfrc_applied))
    result = dynamics.run(model, solve) if launch is None else _leaf(dynamics.build(model), solve, launch)
    updates = dict(outputs, qacc=result.qacc_smooth, qfrc_constraint=coupling)
    if held.any():
        from neuron_sim.coupling.wiring import _joined

        # a held row keeps its SPH state and wall ports; its sample velocities, reactions and impulses are zero
        updates.update({name: _joined.keep(getattr(advanced, name), getattr(data, name), held)
                        for name in dict.fromkeys((*step_sph.BINDING.writes, *_WALL))})
        updates.update({name: _joined.keep(updates[name], 0, held) for name in _OUTPUT})
    return advanced.replace(**updates)


def _exchange(model, data, launch, fluid, held):
    """The SPH advance, the exchange, the merge and the projection on a batch without a held row; the rows
    ``held`` (finite stand-ins) and the rows whose sample points or reactions come out non-finite put no load on
    their bodies. Returns the advanced batch, the generalized load and the sample and impulse outputs."""
    from neuron_sim.coupling.wiring import _rigid

    if launch is None:
        from neuron_sim.coupling.exchange.coupling_generalized_load import reference as project
        from neuron_sim.coupling.exchange.coupling_point_motion import reference as motion
        from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as merge
        from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import reference as exchange
        from neuron_sim.sph.core.step_sph import reference as particles
    else:
        from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as project
        from neuron_sim.coupling.exchange.coupling_point_motion import kernel as motion
        from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as merge
        from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as exchange

    config = step_sph._config(model)
    entry = step_sph._snapshot(data)
    frame = round(float(data.time[0]) / model.opt.timestep)
    ports = _ports(model, entry, data.sph_owner, data.sph_sample_id, frame)
    owners = np.zeros_like(entry.wall_id)
    walls = np.zeros_like(data.sph_owner)
    for route in ports.routes:
        owners[route.env, route.sample] = walls[route.env, route.wall] = route.body
    omega, velocity = data.cvel[..., :3], data.cvel[..., 3:]
    valid = entry.boundary_valid
    local = _record_local(model, data, owners) if _com_pass(model) else data.sph_local
    args = (data.xipos, data.xquat, np.zeros_like(data.xipos), velocity, omega, owners, local, valid, valid)
    points = motion.run(*args, **({} if launch is None else {'launch': launch}))
    wall = np.arange(data.nenv)[:, None], walls
    snapshot = data.replace(sph_boundary_pos=points.point_position, sph_wall_center=data.xipos[wall],
                            sph_wall_vel=velocity[wall], sph_wall_omega=omega[wall])
    advanced = particles.run(model, snapshot) if launch is None else fluid.run(snapshot, launch)
    fixed = np.broadcast_to(model.body_weldid == 0, data.xipos.shape[:2])
    # The exchange's own free-body advance is never committed: the bodies respond through the projected load,
    # solved with the step's mass matrix (qLD), which follows per-environment body records (a mass, centre of
    # mass or shape draw, ns.rigid.Options(body_override=True)). Every body enters the exchange as kinematic,
    # so the body mass and inertia given here (the model's) reach none of its outputs.
    inertia = np.stack([np.diag(row) for row in model.body_inertia]).astype(data.dtype)
    kinematic = np.ones(fixed.shape, bool)
    inputs = (entry.pos, entry.vel, entry.mass, advanced.sph_density, entry.valid, local,
              entry.boundary_mass, valid, entry.wall_id, data.sph_owner, data.xipos, data.xquat, velocity, omega,
              model.body_mass, inertia, entry.boundary_pair, entry.boundary_pair_valid, entry.support[0],
              entry.material_params[..., 0], entry.material_params[..., 1], config.viscosity, entry.dt, fixed,
              kinematic)
    if launch is None:
        probe = exchange.run(*inputs)
    else:
        packed = exchange.bind(*inputs)
        kernel = exchange.build(config.nparticle, config.nboundary, config.nwall, model.nbody, config.nboundary_pair)
        probe = exchange.Exchange(**exchange.execute(kernel, packed, launch))
    source = merge.from_exchange('sph', probe, data.sph_sample_id, owners, valid, 0., entry.dt)
    # a held row, or one whose sample points or reactions came out non-finite, puts no load on its bodies
    quiet = held | _rigid.blown(source)
    inputs = (data.xipos, fixed, 0., entry.dt, [_rigid.quiet(source, quiet)])
    if launch is None:
        loads = merge.run(*inputs)
    else:
        sizes, packed = merge.bind(*inputs)
        loads = merge.unpack(_leaf(merge.build(sizes), packed, launch), sizes)
    ids = _ids(data, model.nbody)
    inputs = (model, data.cdof, data.subtree_com, ids, ids, loads.body_impulse, loads.angular_impulse,
              data.xipos, entry.dt, np.ones_like(fixed), fixed)
    if launch is None:
        projected = project.run(*inputs)
    else:
        projected = project.unpack(_leaf(project.build(model, model.nbody), project.pack(*inputs), launch))
    coupling = projected.qfrc_coupling
    if quiet.any():
        coupling = np.where(quiet[:, None], np.zeros((), coupling.dtype), coupling)
    outputs = dict(sph_sample_velocity=points.point_velocity, sph_sample_reaction=probe.reaction,
                   sph_impulse=loads.body_impulse, sph_angular_impulse=loads.angular_impulse)
    return advanced, coupling, outputs


def run(model, data):
    return _step(model, data)


def build(model, G=1):
    from neuron_sim.runtime import conv as _conv

    if G != 1:
        raise ValueError('SPH rigid step requires G=1')
    fluid = step_sph.build(model)
    return _conv.LocalPlan(lambda data, launch: _step(model, data, launch, fluid))
