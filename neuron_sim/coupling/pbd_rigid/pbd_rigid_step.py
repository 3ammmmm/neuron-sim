"""One Euler prediction, one ordered PBD exchange and one mechanical commit.

A diverged environment does not stop the batch. An enabled environment in which a valid PBD node holds a NaN or an
Inf in its position, velocity or inverse mass, the PBD distance history a non-finite multiplier on a valid slot,
or the kept link history a non-finite multiplier, weight, anchor or compliance on a valid link
(:func:`diverged`), or whose bodies hold one in ``xpos``, ``xquat``, ``cvel``, ``cdof`` or ``subtree_com``, is held
on cpu and simulator as a disabled environment is (``enabled`` False): its bodies take the free Euler step, and it
keeps its nodes, its PBD history and its link history (the ``old_`` outputs). Its other outputs read as a disabled
row's: zero, and -1 for ``claimed_slot``, ``source_body_id`` and ``projected_source_id``, so it shows no load
(impulses, forces, ``qfrc_coupling``) and claims no slot. A row whose link deltas come out non-finite in the
step puts no load on its bodies either; its nodes and history take the step, so a read shows them and
:func:`diverged` names it. The trainium program holds such a row too (its body pose and velocity are ``qpos`` and
``qvel`` there): its bodies take the free Euler step, and it keeps its nodes (``pr_position``, ``pr_velocity``),
its PBD history and scratch (``pr_distance_old_*``, ``pr_distance_claimed_slot``,
``pr_distance_initial_multiplier``, ``pr_distance_predicted_position``) and its link history (``pr_old``), as cpu
keeps them. Its other outputs read as a disabled row's on cpu: zero, and -1 for ``pr_claimed_slot``; so the load
outputs, the exchange pose and velocity, the anchors, the multipliers, the solved and active flags and the sweep
traces show nothing. A disabled row (``enabled`` False) reads the same on trainium as on cpu: it keeps its nodes and
its PBD history and scratch, its other outputs read zero (-1 for ``pr_claimed_slot``), it shows no load, and it
drops its link history (``pr_old`` all zero, as cpu clears its ``old_`` history), so it resumes with none. The
claimed slots (``pr_claimed_slot``, ``pr_distance_claimed_slot``) start and reset at -1, as on cpu.
``sim.solver('coupling').diverged()`` names the row on every device and ``Sim.reset`` of the
environment recovers it.

A held row keeps its link history by link ID: when :func:`set_links` changes the link order while the row is held,
its kept slots follow their link IDs to the new order, and a kept slot whose link left the table, or whose link now
joins other nodes or another body, is no longer valid. :func:`set_links` also makes the new links the reset value
on every device (on trainium, of the program's reset table), so a row ``Sim.reset`` recovers starts from the
current links with no history. Every environment holds the same link table (``link_id``, ``link_nodes``,
``link_bodies``); a batch whose environments hold different tables (rows put back from a state saved before
:func:`set_links`) is refused.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import layout, step_extension
from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports
from neuron_sim.pbd.core import step_pbd
from neuron_sim.coupling.exchange.coupling_generalized_load import static as coupling_generalized_load
from neuron_sim.coupling.exchange.coupling_point_motion import static as coupling_point_motion
from neuron_sim.coupling.exchange.coupling_wrench_merge import static as coupling_wrench_merge
from neuron_sim.rigid.integrators.integrate_euler import static as integrate_euler
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import static as pbd_rigid_exchange
from neuron_sim.pbd.core import pbd_step_state
from neuron_sim.types import Binding, IntegratorType, JointType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_step",
    summary="One Euler prediction, one ordered PBD exchange and one mechanical commit per step.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "record_ports", "with_records", "resident_extension", "resident_inputs", "enable", "set_links",
          "read_state", "diverged", "run", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)

_SHARED = ('link_id', 'link_nodes', 'link_bodies')
_LINK = (*_SHARED, 'generation', 'weights', 'local_anchor', 'compliance', 'constraint_valid')
_BODY = ('body_inv_mass', 'inv_inertia', 'body_valid')
_HISTORY = pbd_rigid_exchange.History._fields
_OUTPUT = (*pbd_rigid_exchange.BINDING.writes[:-1], *('old_' + key for key in _HISTORY),
           *coupling_point_motion.BINDING.writes, *coupling_wrench_merge.BINDING.writes,
           *coupling_generalized_load.BINDING.writes, 'pre_anchor', 'distance_position',
           'predicted_xpos', 'predicted_xquat')
_IDS = ('link_id', 'node_id', 'rigid_id')


def _key(name):
    return 'joint_pbd_' + name


BINDING = Binding('pbd_rigid_step', (*integrate_euler.BINDING.reads, 'qacc_warmstart', 'xpos', 'xquat',
                  'cvel', 'cdof', 'subtree_com', *step_pbd.BINDING.reads, *map(_key, (*_LINK, *_BODY)),
                  *(_key('old_' + name) for name in _HISTORY)),
                  ('qpos', 'qvel', 'time', *step_pbd.BINDING.writes, *map(_key, _OUTPUT)))


@dataclass(frozen=True)
class _Coupled(step_pbd._Advance):
    bodies: tuple = ()
    rigid_id: tuple = ()
    iterations: int = 0


def _com_pass(model):
    """True when the model declares a centre-of-mass pass (any ``ns.randomize.Options``,
    ``ns.rigid.Options(body_override=True)``): the body masses, inertias and ``xipos`` then follow the
    per-environment record."""
    from neuron_sim.runtime import plan

    return any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
               for item in plan.declarations(model))


def record_ports(items):
    """``(mass, ipos, inertia)`` ports of the body records of the centre-of-mass pass among ``items``, or ``()``.

    The pass of ``ns.rigid.Options(body_override=...)`` or ``ns.randomize.Options`` reads, after the
    ``com_pos`` inputs, the per-environment ``body_mass`` (env, body), ``body_ipos`` (env, body, 3, body axes)
    and ``body_inertia`` (env, body, 3, 3, central, body axes) records. A pass that reads anything else gives
    ``()``.
    """
    from neuron_sim.rigid.core.com_pos.static import BINDING as COM_POS
    from neuron_sim.runtime import plan

    item = plan.com_pass(items)
    if item is None:
        return ()
    reads, base = item.binding.reads, COM_POS.reads
    if reads[:len(base)] != base or len(reads) != len(base) + 3:
        return ()
    return tuple(reads[len(base):])


def with_records(item, items):
    """``item`` (the pbd-rigid step) also reading the body records of the centre-of-mass pass among ``items``;
    ``item`` itself when there are none or ``item`` is not that step.

    The coupling attachment calls this in its ``compose``, with every item declared before the link. The step
    then turns each body about its record centre of mass with the record mass and inertia (see :func:`enable`).
    It runs its host form (``run``) on device ``"simulator"`` then; the trainium program has no record inputs and
    is refused (:func:`_refuse_com_pass`). Record ports the pass stores under another batch field are read from
    that field.
    """
    from neuron_sim.runtime import plan

    if not isinstance(item, _Coupled):
        return item
    ports = record_ports(items)
    missing = tuple(port for port in ports if port not in item.binding.reads)
    if not missing:
        return item
    binding = replace(item.binding, reads=(*item.binding.reads, *missing))
    stored = dict(item.stored_as)
    stored.update((port, name) for port, name in plan.com_pass(items).stored_as if port in missing)
    return replace(item, binding=binding, implementation=plan.Implementation(binding, run, build, host=True),
                   stored_as=tuple(stored.items()))


def _reads_records(model, item=None):
    """True when ``item`` (by default the declared pbd-rigid step) reads the body records of the declared
    centre-of-mass pass."""
    from neuron_sim.runtime import plan

    items = plan.declarations(model)
    ports = record_ports(items)
    if item is None:
        item = next((item for item in items if isinstance(item, _Coupled)), None)
    return bool(ports) and item is not None and all(port in item.binding.reads for port in ports)


def _refuse_com_pass(sim, item=None):
    """Refuse the pbd-rigid link next to a centre-of-mass pass it cannot follow.

    On ``"cpu"`` and ``"simulator"`` the step reads the body records (:func:`with_records`) and turns each body
    about its record centre of mass with the record mass and inertia; a step declared without them (a pass
    whose records the step cannot name) is refused. The trainium program packs the body constants of the model
    and is refused next to any pass.
    """
    from neuron_sim.errors import UnsupportedSettingError

    if not _com_pass(sim._model):
        return
    if sim._device == 'trn':
        raise UnsupportedSettingError(
            "coupling Options.links: the pbd-rigid link (PBD attach= or Link('pbd', 'rigid')) on trainium uses the "
            "model's body masses, inertias and centres of mass; it cannot run with per-environment body records "
            '(any ns.randomize.Options, which declares them even with material ranges only, or '
            'ns.rigid.Options(body_override=True)); use device "cpu" or "simulator"')
    if not _reads_records(sim._model, item):
        raise UnsupportedSettingError(
            "coupling Options.links: the pbd-rigid link (PBD attach= or Link('pbd', 'rigid')) does not read the "
            'per-environment body records of the centre-of-mass pass; attach it through ns.coupling.Options '
            '(or PBD attach=), which adds them')


def _records(model, data):
    """(env, body) record masses, (env, body, 3) record centres of mass and (env, body, 3, 3) record central
    inertias (body axes) the step reads, or None when the model declares no centre-of-mass pass."""
    from neuron_sim.runtime import plan

    ports = record_ports(plan.declarations(model))
    if not ports:
        if _com_pass(model):
            from neuron_sim.errors import UnsupportedSettingError

            raise UnsupportedSettingError('pbd_rigid_step: the centre-of-mass pass reads no body records the '
                                          'link can name')
        return None
    missing = [port for port in ports if not hasattr(data, port)]
    if missing:
        from neuron_sim.errors import UnsupportedSettingError

        raise UnsupportedSettingError(f'pbd_rigid_step: the link step does not read the body records {missing}; '
                                      'declare it through ns.coupling.Options, which adds them (with_records)')
    return tuple(getattr(data, port) for port in ports)


def _record_mobility(fields, mass, central):
    """The link's inverse masses and body-frame inverse inertias from the records: each environment's record
    for a body the link lets translate (rotate), zero where the given value locks it."""
    dtype = fields['body_inv_mass'].dtype
    mass = np.asarray(mass, np.float64)
    inverse_mass = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)
    inverse_inertia = np.linalg.pinv(np.asarray(central, np.float64), hermitian=True)
    moving = fields['body_inv_mass'] > 0
    spinning = fields['inv_inertia'].any(axis=(-1, -2))
    return dict(fields, body_inv_mass=np.where(moving, inverse_mass, 0).astype(dtype),
                inv_inertia=np.where(spinning[..., None, None], inverse_inertia, 0).astype(dtype))


def _shift_history(old, shift, rigid_id):
    """``old`` with each link's anchor measured from the record centre of mass of its body (``shift`` (env, body,
    3), body axes); rows whose body is not linked keep their anchor."""
    lookup = {int(key): slot for slot, key in enumerate(np.asarray(rigid_id).ravel())}
    anchor = np.array(old.local_anchor, copy=True)
    for row, key in enumerate(np.asarray(old.rigid_id).ravel()):
        slot = lookup.get(int(key))
        if slot is not None:
            anchor[:, row] -= shift[:, slot]
    return old._replace(local_anchor=anchor.astype(old.local_anchor.dtype, copy=False))


def _config(model):
    return next(item for item in step_extension.declarations(model) if isinstance(item, _Coupled))


@dataclass(frozen=True)
class _Resident(step_extension.StepExtension):
    runner: object = field(default=None, compare=False, repr=False)
    rigid_id: tuple = ()


def resident_extension(state, ports, enabled, *, old_outputs=None):
    """Declare a two-sweep free-body frame with model-local history and diagnostics."""
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel as exchange
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident

    runner = pbd_rigid_resident.build(state.plan, ports.spec, integrated=True)
    initial = resident_inputs(runner, state, ports, enabled, initial=True)
    for key, value in (old_outputs or {}).items():
        if key not in runner.plan.outputs or key in initial:
            raise ValueError(f'not a previous output: {key}')
        initial[key] = value
    fields = tuple(spec for spec in runner.extension.state if not spec.name.startswith('pr_predicted_'))
    rigid_id = tuple(exchange._unpack(ports.data.rigid_id[0], np.uint64))
    return _Resident(pbd_rigid_resident.BINDING, 'integrated', fields, runner=runner, rigid_id=rigid_id), initial


def resident_inputs(runner, state, ports, enabled, *, initial=False):
    """Pack runtime routes, including simultaneous distance edge and endpoint reversal."""
    topology = runner.topology
    reverse = state.plan.distance != topology.distance
    if reverse and state.plan.distance != tuple(pair[::-1] for pair in topology.distance[::-1]):
        raise ValueError('unsupported distance permutation')
    values = replace(runner, topology=replace(topology, distance=state.plan.distance)).inputs(
        state, ports, enabled, initial=initial)
    values.pop('pr_predicted_xpos')
    values.pop('pr_predicted_xquat')
    values['pr_reverse'] = np.full((len(enabled), 1, 1), reverse, np.int32)
    return values


def _ids(value):
    value = np.asarray(value)
    if value.dtype.kind not in 'iu' or (value < 0).any():
        raise ValueError('expected nonnegative integer identities')
    return value.astype(np.uint64)


def _pack_links(count, inputs):
    if inputs.keys() != set(_LINK):
        raise ValueError(f'expected joint fields: {_LINK}')
    values = dict(inputs)
    for name in _SHARED:
        value = _ids(values[name])
        if name == 'link_id' and (value.ndim != 1 or len(np.unique(value)) != value.size):
            raise ValueError('expected unique link IDs')
        values[name] = np.broadcast_to(value, (count, *value.shape))
    values['generation'] = _ids(values['generation'])
    return values


def _history_start(values):
    """The kept link history (``joint_pbd_old_*``) of packed link inputs ``values``: the links themselves, with no
    valid slot and zero multipliers.

    The nodes of each link are in ascending ID order and its weights follow them, the order in which the exchange
    writes its history (``pbd_rigid_exchange``): a held row compares its kept history with the step's by these
    IDs, so a start in the given order would read as a changed link and drop the row's kept slots."""
    order = np.argsort(values['link_nodes'], axis=-1)
    sorted_as = {'link_nodes': np.take_along_axis(values['link_nodes'], order, axis=-1),
                 'weights': np.take_along_axis(values['weights'], np.broadcast_to(order, values['weights'].shape),
                                               axis=-1)}
    start = {}
    for name in _HISTORY:
        if name in ('valid', 'multiplier'):
            value = np.zeros_like(values['constraint_valid' if name == 'valid' else 'local_anchor'])
        else:
            source = {'node_id': 'link_nodes', 'rigid_id': 'link_bodies'}.get(name, name)
            value = sorted_as.get(source, values[source])
        start[_key('old_' + name)] = value
    return start


def _as_ids(value):
    """Identity field ``value`` as uint64; a field stored as two uint32 words per value is viewed as one."""
    value = np.asarray(value)
    return value.view(np.uint64)[..., 0] if value.dtype == np.uint32 else value


def _check_one_table(data):
    """Refuse a batch whose environments hold different link tables (``link_id``, ``link_nodes``,
    ``link_bodies``); the step and the heat term route every environment by one table."""
    for name in _SHARED:
        value = _as_ids(getattr(data, _key(name)))
        if len(value) > 1 and not (value == value[:1]).all():
            raise ValueError('pbd-rigid link: environments hold different link tables (Sim.reset or a state put back '
                             'after set_links); call sim.solver("coupling").write(...) with the links again')


def _sizes(nodes, bodies, links, width, rounds, dofs):
    vector = (links, 3)
    trace = (rounds, links)
    result = dict(position=(nodes, 3), velocity=(nodes, 3), distance_position=(nodes, 3),
                  xquat=(bodies, 4), predicted_xquat=(bodies, 4), response=(*trace, 3, 3),
                  correction=(*trace, width, 3), no_response=trace, xfrc_applied=(bodies, 6),
                  qfrc_coupling=(dofs,), dof_valid=(dofs,))
    for name in ('xpos', 'predicted_xpos', 'body_velocity', 'omega', *coupling_wrench_merge.BINDING.writes[:6]):
        result[name] = (bodies, 3)
    for name in ('material_anchor', 'rigid_anchor', 'multiplier', 'previous_multiplier',
                 'point_position', 'point_velocity'):
        result[name] = vector
    for name in ('delta_multiplier', 'translation', 'rotation', 'multiplier_history', 'pre_anchor'):
        result[name] = (rounds, *vector)
    for name in ('active', 'claimed_slot', 'point_valid', 'source_valid'):
        result[name] = (links,)
    for name in ('projected', 'source_body_id', 'projected_source_id'):
        result[name] = (bodies,)
    return result


def enable(sim, plan, *, bodies, rigid_id, iterations, body_inv_mass, inv_inertia, body_valid,
           links, enabled=None, old_outputs=None, **nodes):
    """Bind centered free joints or stationary world children. bodies are Sim body slots.

    links uses persistent endpoints. Supply body-frame inverse inertia and
    inverse mass per environment; zeros lock rotation and translation respectively.
    The projected load is a diagnostic, not an additional external force.
    On trn, old_outputs seeds pr_ fields in resident readback layout.

    Next to per-environment body records (any ``ns.randomize.Options``,
    ``ns.rigid.Options(body_override=True)``) the step reads them (:func:`with_records`): each body
    turns about its record centre of mass, the anchors stay where they were placed on the body
    (measured from the body origin, the model's centre of mass), and a body the given values let
    translate (rotate) takes the record mass (record central inertia) in place of the given
    value. The exchange outputs (``xpos``, ``predicted_xpos``, ``body_velocity``) are then those of
    the record centre of mass. The trainium program is refused next to records.
    """
    model, count = sim._model, sim._data.nenv
    if sim._device == 'trn':
        _refuse_com_pass(sim)
    if sim._data.dtype != np.float32 or not count:
        raise ValueError('expected a nonempty float32 batch')
    if model.opt.integrator != IntegratorType.EULER or model.na:
        raise ValueError('expected Euler without activation state')
    if enabled is not None and (enabled.dtype != np.bool_ or enabled.shape != (count,)):
        raise ValueError('expected a boolean enabled mask per environment')
    bodies = tuple(map(int, _ids(bodies)))
    rigid_id = _ids(rigid_id)
    if not bodies or len(set(bodies)) != len(bodies) or len(bodies) != len(rigid_id):
        raise ValueError('expected distinct body slots with persistent IDs')
    for slot, body in enumerate(bodies):
        if body >= model.nbody or model.body_parentid[body] or np.any(model.body_ipos[body]):
            raise ValueError('expected COM-centered world children')
        joint = model.body_jntadr[body]
        if joint < 0:
            if model.body_mocapid[body] >= 0 or body_inv_mass[:, slot].any() or inv_inertia[:, slot].any():
                raise ValueError('stationary supports require zero mobility')
        elif model.jnt_type[joint] != JointType.FREE:
            raise ValueError('expected a free joint')
    state = pbd_step_state.bind(plan, sim._data.dtype.type(model.opt.timestep), **nodes)
    values = _pack_links(count, links)
    values.update(body_inv_mass=body_inv_mass, inv_inertia=inv_inertia, body_valid=body_valid)
    if sim._device == 'trn':
        if bodies != (1,) or model.nq != 7:
            raise ValueError('expected one free body')
        pose = sim.read('qpos')['qpos'][:, None]
        center, quat = pose[..., :3], pose[..., 3:]
    else:
        center = sim._data.xpos[:, bodies]
        quat = sim._data.xquat[:, bodies]
    ports = pbd_rigid_ports.bind_joint(state, state.data['position'], rigid_id=rigid_id, iterations=iterations,
                                     xpos=center, xquat=quat, predicted_xpos=center, predicted_xquat=quat,
                                     **{name: value[0] if name in _SHARED else value
                                        for name, value in values.items()})
    if sim._device == 'trn':
        item, initial = resident_extension(state, ports, np.ones(count, bool) if enabled is None else enabled,
                                           old_outputs=old_outputs)
        return step_extension.enable(sim, item, **initial)
    if old_outputs is not None:
        raise ValueError('old_outputs requires the resident step')
    spec = ports.spec
    initial = {'pbd_' + name: step_pbd._pack(name, value) for name, value in state.data.items()}
    initial['pbd_groups'] = step_pbd._groups(plan, plan.schedule, count)
    initial['pbd_enabled'] = np.ones(count, bool) if enabled is None else enabled
    for name, value in values.items():
        initial[_key(name)] = value
    initial.update(_history_start(values))
    kinds = {'f': 'real', 'i': 'int', 'b': 'bool', 'u': 'uint64'}
    fields = [layout.FieldSpec(name, value.shape[1:], kinds[value.dtype.kind], 'pbd', name)
              for name, value in initial.items()]
    for name, shape in _sizes(spec.particles, spec.bodies, spec.links, spec.width, iterations, model.nv).items():
        kind = 'real'
        if name in ('claimed_slot', 'source_body_id', 'projected_source_id'):
            kind = 'int'
        elif name in ('active', 'no_response', 'point_valid', 'source_valid', 'dof_valid', 'projected'):
            kind = 'bool'
        fields.append(layout.FieldSpec(_key(name), shape, kind, 'pbd', _key(name), zero=-1 if kind == 'int' else 0))
    item = _Coupled(BINDING, 'integrated', tuple(fields), topology=plan, bodies=bodies,
                    rigid_id=tuple(rigid_id), iterations=int(iterations))
    # the body records of a centre-of-mass pass already declared on the simulation
    item = with_records(item, step_extension.declarations(model))
    role = 'reference' if sim._device == 'reference' else 'kernel'
    this = ops.own_module(__name__)
    if ops.provide(BINDING.segment, role, this) is not this:
        raise ImportError(f'conflicting adapter: {ops.label(BINDING.segment, role)}')
    _refuse_com_pass(sim, item)
    step_extension.enable(sim, item, **initial)


def set_links(sim, **links):
    """Replace current link inputs at fixed capacity without touching the old snapshot.

    The new links are also the reset value of every environment, on every device: a row ``Sim.reset``
    recovers takes them, so every environment keeps the same link table. On cpu and simulator the row starts
    with an empty link history. On trainium the program's reset table takes the new link inputs (``pr_routes``,
    ``pr_identity``, ``pr_constraint_valid``, ``pr_weights``, ``pr_local_anchor``, ``pr_compliance``) and an
    empty link history (``pr_old`` all zero: no record is solved, so none matches a link).
    """
    if sim._device == 'trn':
        item = next(item for item in step_extension.declarations(sim._model) if isinstance(item, _Resident))
        count, spec = sim._data.nenv, item.runner.spec
        values = _pack_links(count, links)
        nodes = pbd_rigid_ports._slots(item.runner.topology.node_id, values['link_nodes'][0])
        bodies = pbd_rigid_ports._slots(item.rigid_id, values['link_bodies'][0])
        valid = values['constraint_valid']
        if valid.dtype != np.bool_ or valid.shape != (count, spec.links) or nodes.shape != (spec.links, spec.width):
            raise ValueError('invalid resident link capacity or mask')
        routes = np.column_stack((nodes, bodies)).astype(np.float32)
        words = pbd_rigid_exchange._words
        identity = np.concatenate((words(values['link_id']), words(values['generation'])), -1)
        current = dict(pr_routes=np.broadcast_to(routes, (count, *routes.shape)), pr_identity=identity,
                       pr_constraint_valid=valid[..., None].astype(np.int32), pr_weights=values['weights'],
                       pr_local_anchor=values['local_anchor'], pr_compliance=values['compliance'][..., None])
        sim.write(**current)
        # the reset value: Sim.reset restores the device reset table, which sim.write does not change
        table = sim._data.spare.get('reset', {})
        if 'pr_old' in table:
            current['pr_old'] = np.zeros((), np.float32)
        for name, value in current.items():
            if name in table:
                sim._set_initial(name, np.arange(count), value)
        return None
    _config(sim._model)
    count = sim._data.nenv
    values = _pack_links(count, links)
    updates = {}
    for name, value in values.items():
        original = getattr(sim._data, _key(name))
        if value.shape != original.shape or value.dtype != original.dtype:
            raise ValueError(f'incompatible link input: {name}')
        updates[_key(name)] = value.copy()
    sim._data = sim._data.replace(**updates)
    # the reset value: the new links with an empty history, as enable gives them
    table = sim.__dict__.get('_step_initial', {})
    for name, value in {**{_key(name): value for name, value in values.items()}, **_history_start(values)}.items():
        if name in table:
            sim._set_initial(name, np.arange(count), value)


def read_state(sim):
    """Return independent node, exchange, motion and load snapshots."""
    if sim._device == 'trn':
        return step_extension.read_state(sim)
    _config(sim._model)
    return dict(nodes=step_pbd.read_state(sim), **{name: getattr(sim._data, _key(name)).copy() for name in _OUTPUT})


def _launch(kernel, data, launch):
    chunks = [launch(kernel, *args) for args in kernel.batches(data)]
    updates = {}
    for name, parts in zip(kernel.output_names or kernel.writes, zip(*chunks, strict=True), strict=True):
        target = getattr(data, name)
        values = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
        updates[name] = values.astype(target.dtype, copy=False)
    return data.replace(**updates)


def _trace_kernel(spec, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel as exchange
    from neuron_sim.pbd.scheduling.pbd_frame_history.kernel import _scratch
    from neuron_sim.primitives.prim_rsqrt import emit_normalize3

    cx = _conv.Context(group)
    bodies, links = spec.bodies, max(1, spec.links)
    samples = max(1, spec.links * spec.iterations)
    sizes = dict(center=(bodies, 3), quat=(bodies, 4), route=(links, 1), anchor=(links, 3),
                 move=(samples, 3), spin=(samples, 3), final=(bodies, 4), omega=(bodies, 3))
    center, quat, route, anchor, move, spin, final, omega = [cx.temp(*size) for size in sizes.values()]
    points = cx.binary('fill', move, 0.)
    for index in range(spec.links * spec.iterations):
        with _scratch(cx):
            row = index % spec.links
            masks = exchange._masks(cx, route.rows(row, 1), bodies)
            origin = exchange._gather(cx, center, [masks])
            orientation = exchange._gather(cx, quat, [masks])
            arm = _math.emit_rotate(cx, anchor.rows(row, 1), orientation)
            cx.issue('add', points.rows(index, 1), origin, arm)
            if index + 1 < spec.links * spec.iterations:
                cx.issue('add', origin, origin, move.rows(index, 1))
                axis, angle = emit_normalize3(cx, spin.rows(index, 1))
                delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
                updated = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, orientation))
                exchange._put(cx, orientation, updated, exchange.joint._positive(cx, angle))
                for slot, mask in enumerate(masks):
                    exchange._put(cx, center.rows(slot, 1), origin, mask)
                    exchange._put(cx, quat.rows(slot, 1), orientation, mask)
    local = _math.emit_rotate(cx, omega, _math.emit_quat_inv(cx, final))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = (points.slot, local.slot)
    cx.instructions['DMA'] = len(sizes) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    @nki.jit
    def trace(center, quat, route, anchor, move, spin, final, omega):
        tiles = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((center, quat, route, anchor, move, spin, final, omega)):
            nisa.dma_copy(dst=tiles[index], src=value)
        _chol.execute_ops(tiles, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel('pbd_rigid_trace', tuple(sizes), ('pre_anchor', 'local_omega'), group,
                        cx.instructions, cx.slot_bytes, trace, shapes[:len(sizes)])


def _device_exchange(model, ports, launch, group):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel as exchange

    spec, packed = ports.spec, ports.data
    program, trace = model.cache((__name__, spec, group),
                                 lambda: (exchange.build(spec, group), _trace_kernel(spec, group)))
    starts = []

    def observe(leaf, *args):
        outputs = launch(leaf, *args)
        if leaf.segment == 'pbd_rigid_exchange_initialize':
            starts.append(outputs[1:3])
        return outputs

    result = program.run(packed, observe)
    count = packed.nenv
    center, quat = [np.concatenate(parts).reshape(-1, spec.bodies, width)[:count]
                    for parts, width in zip(zip(*starts, strict=True), (3, 4), strict=True)]
    blank = np.zeros((count, 1, 3), np.float32)
    data = SimpleNamespace(nenv=count, center=center, quat=quat, route=packed.routes[..., -1],
                           anchor=packed.local_anchor, move=result.translation if result.translation.size else blank,
                           spin=result.rotation if result.rotation.size else blank,
                           final=result.xquat, omega=result.omega)
    chunks = [launch(trace, *args) for args in trace.batches(data)]
    points, local = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
                     for parts in zip(*chunks, strict=True)]
    return result, points[:, :spec.links * spec.iterations].reshape(result.translation.shape), local


def _reference_exchange(state, predicted, ports, fields):
    from neuron_sim.primitives.vector_math import reference as _math
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as exchange

    values = state.data
    result = exchange.run(values['timestep'][0], values['original_position'], predicted, values['inv_mass'],
                          values['valid'], bindings=ports.bindings, body_id=ports.body_id,
                          node_id=np.asarray(state.plan.node_id, np.uint64), **fields)
    moving = fields['body_valid'] & (fields['body_inv_mass'] > 0)
    spinning = fields['body_valid'] & fields['inv_inertia'].any(axis=(-1, -2))
    center = np.where(moving[..., None], fields['predicted_xpos'], fields['xpos'])
    quat = np.where(spinning[..., None], fields['predicted_xquat'], fields['xquat'])
    points = np.empty_like(result.translation)
    for sweep in range(fields['iterations']):
        for row, body in enumerate(ports.body_id):
            index = (slice(None), sweep, row)
            points[index] = center[:, body] + _math.rotate(fields['local_anchor'][:, row], quat[:, body])
            center[:, body] += result.translation[index]
            axis, angle = _math.normalize_with_norm(result.rotation[index])
            change = _math.axis_angle_to_quat(axis, angle)
            turn = angle > 0
            quat[turn, body] = _math.normalize(_math.quat_mul(change[turn], quat[turn, body]))
    return result, points, _math.rotate(result.omega, _math.quat_inv(result.xquat))


def _settle(model, data, rows, bodies, fields, ports, result, motion, points, launch, group):
    if launch is None:
        from neuron_sim.coupling.exchange.coupling_generalized_load import reference as load
        from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as merge
    else:
        from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as load
        from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as merge

    dt = data.pbd_timestep[rows]
    fixed = (fields['body_inv_mass'] == 0) & ~fields['inv_inertia'].any(axis=(-1, -2))
    targets = np.broadcast_to(ports.body_id, result.active.shape)
    source = merge.from_exchange('pbd', result, np.broadcast_to(fields['link_id'], targets.shape), targets,
                                 motion.point_valid, 0., dt, point=points)
    # a row whose link deltas or points came out non-finite puts no load on its bodies (module docstring)
    from neuron_sim.coupling.wiring import _rigid

    source = _rigid.quiet(source, _rigid.blown(source))
    args = fields['xpos'], fixed, 0., dt, [source]
    if launch is None:
        merged = merge.run(*args)
    else:
        spec, packed = merge.bind(*args)
        program = model.cache((__name__, 'merge', spec, group), lambda: merge.build(spec, group))
        merged = merge.unpack(_launch(program, packed, launch), spec)
    owners = np.broadcast_to(np.asarray(bodies, np.int32), fixed.shape)
    live = np.zeros_like(fixed)
    for row, body in enumerate(ports.body_id):
        live[:, body] |= merged.source_valid[:, row]
    args = (model, data.cdof[rows], data.subtree_com[rows], owners, owners, merged.body_impulse,
            merged.angular_impulse, fields['xpos'], dt, live, fixed)
    if launch is None:
        projected = load.run(*args)
    else:
        program = model.cache((__name__, 'load', group), lambda: load.build(model, len(bodies), group))
        projected = load.unpack(_launch(program, load.pack(*args), launch))
    return merged, projected


def _joint(model, config, data, free, rows, state, predicted, launch, group):
    if launch is None:
        from neuron_sim.coupling.exchange.coupling_point_motion import reference as boundary
    else:
        from neuron_sim.coupling.exchange.coupling_point_motion import kernel as boundary

    def read(name):
        value = getattr(data, _key(name))[rows]
        if value.dtype == np.uint32:
            value = value.view(np.uint64)[..., 0]
        return value

    old = _history(read)
    bodies = config.bodies
    center, quat = data.xpos[rows][:, bodies], data.xquat[rows][:, bodies]
    predicted_center, predicted_quat = center.copy(), quat.copy()
    velocity = np.zeros_like(center)
    addresses = []
    for slot, body in enumerate(bodies):
        joint = model.body_jntadr[body]
        if joint >= 0:
            pos, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            predicted_center[:, slot] = free.qpos[rows, pos:pos + 3]
            predicted_quat[:, slot] = free.qpos[rows, pos + 3:pos + 7]
            velocity[:, slot] = data.qvel[rows, dof:dof + 3]
            addresses.append((slot, pos, dof))
    rigid_id = np.asarray(config.rigid_id, np.uint64)
    link_bodies = read('link_bodies')[0]
    given = {name: read(name) for name in (*_BODY, *_LINK[3:])}
    records = _records(model, data)
    shift = slots = None
    if records is not None:
        # Under body records each body turns about its record centre of mass (body_ipos record, body axes): the
        # centres, their velocities and the anchors move there, and the mobility is the record's.
        from neuron_sim.primitives.vector_math.reference import rotate

        mass, ipos, central = (np.asarray(value)[rows][:, bodies] for value in records)
        shift = ipos.astype(center.dtype, copy=False)
        arm = rotate(shift, quat)
        velocity = velocity + np.cross(data.cvel[rows][:, bodies, :3], arm)
        center = (center + arm).astype(quat.dtype, copy=False)
        predicted_center = (predicted_center + rotate(shift, predicted_quat)).astype(quat.dtype, copy=False)
        slots = pbd_rigid_ports._slots(rigid_id, link_bodies)
        anchor = given['local_anchor']
        given['local_anchor'] = (anchor - shift[:, slots]).astype(anchor.dtype)
        given = _record_mobility(given, mass, central)
        old = _shift_history(old, shift, rigid_id)
    fields = dict(xpos=center, xquat=quat, predicted_xpos=predicted_center, predicted_xquat=predicted_quat,
                  iterations=config.iterations, rigid_id=rigid_id, history=old,
                  link_id=read('link_id')[0], **given)
    ports = pbd_rigid_ports.bind_joint(state, predicted, link_nodes=read('link_nodes')[0],
                                      link_bodies=link_bodies, **fields)
    valid = fields['body_valid'][:, ports.body_id] & state.data['valid'][:, ports.bindings].all(-1)
    kwargs = {} if launch is None else {'launch': launch, 'G': group}
    velocity[fields['body_inv_mass'] == 0] = 0
    omega = data.cvel[rows][:, bodies, :3]
    omega[~fields['inv_inertia'].any(axis=(-1, -2))] = 0
    motion = boundary.run(center, quat, np.zeros_like(center), velocity, omega,
                          np.broadcast_to(ports.body_id, valid.shape), fields['local_anchor'], valid,
                          fields['constraint_valid'], **kwargs)
    if launch is None:
        result, points, local = _reference_exchange(state, predicted, ports, fields)
    else:
        result, points, local = _device_exchange(model, ports, launch, group)
    merged, projected = _settle(model, data, rows, bodies, fields, ports, result, motion, points, launch, group)
    origin, origin_velocity = result.xpos, result.body_velocity
    if shift is not None:
        # the free joint carries the body origin: back from the record centre of mass
        arm = rotate(shift, result.xquat)
        origin = result.xpos - arm
        origin_velocity = result.body_velocity - np.cross(result.omega, arm)
    for slot, pos, dof in addresses:
        free.qpos[rows, pos:pos + 3] = origin[:, slot]
        free.qpos[rows, pos + 3:pos + 7] = result.xquat[:, slot]
        free.qvel[rows, dof:dof + 3] = origin_velocity[:, slot]
        free.qvel[rows, dof + 3:dof + 6] = local[:, slot]
    outputs = dict(result._asdict(), **motion._asdict(), **merged._asdict(), **projected._asdict(),
                   pre_anchor=points, distance_position=predicted, predicted_xpos=predicted_center,
                   predicted_xquat=predicted_quat)
    history = outputs.pop('history')
    if shift is not None:
        # the history keeps the anchors as given (from the body origin), as set_links and the ledgers take them;
        # the given values themselves, so the next step matches them exactly
        history = history._replace(local_anchor=np.array(anchor, history.local_anchor.dtype))
    for name, value in history._asdict().items():
        outputs['old_' + name] = value
    return outputs


def _history(read):
    """The kept link history of the stepping rows (``read`` gives a field of those rows), with one shared ID table.

    The IDs are those of the first row with a valid kept slot (the first row when none has one): a row
    ``Sim.reset`` recovered has no valid slot, so its reset IDs do not stand for the rows whose history is aligned
    with the IDs of the last step. A row with valid slots under other IDs (a state put back from another table)
    has no history to match this step.
    """
    ids = {name: read('old_' + name) for name in _IDS}
    valid = np.array(read('old_valid'), bool)
    live = np.flatnonzero(valid.any(axis=1))
    source = int(live[0]) if live.size else 0
    same = np.ones(len(valid), bool)
    for value in ids.values():
        same &= (value == value[source:source + 1]).reshape(len(value), -1).all(axis=1)
    valid[~same] = False
    return pbd_rigid_exchange.History(*(ids[name][source] if name in _IDS else valid if name == 'valid'
                                        else read('old_' + name) for name in _HISTORY))


def _realign_held(data, updates, held):
    """Put the kept link history of each ``held`` row in line with the shared link IDs the step wrote in
    ``updates``: each kept slot moves to the slot of its link ID; a slot whose link ID is new, or whose link now
    joins other nodes or another body, is not valid."""
    before = {name: _as_ids(getattr(data, _key('old_' + name))) for name in _IDS}
    after = {name: _as_ids(updates[_key('old_' + name)]) for name in _IDS}
    for row in np.flatnonzero(held):
        if all(np.array_equal(before[name][row], after[name][row]) for name in _IDS):
            continue
        lookup = {int(key): slot for slot, key in enumerate(before['link_id'][row])}
        order = np.array([lookup.get(int(key), -1) for key in after['link_id'][row]], np.intp)
        source = np.maximum(order, 0)
        same = ((order >= 0) & (before['rigid_id'][row][source] == after['rigid_id'][row])
                & (before['node_id'][row][source] == after['node_id'][row]).reshape(len(order), -1).all(axis=1))
        for name in _HISTORY:
            if name not in _IDS:
                key = _key('old_' + name)
                updates[key][row] = getattr(data, key)[row][source]
        updates[_key('old_valid')][row][~same] = False


# body fields whose non-finite value holds an environment (the rigid side of the hold rule)
_BODIES = ('xpos', 'xquat', 'cvel', 'cdof', 'subtree_com')
# the kept link history fields that must be finite on a valid link
_KEPT_REALS = ('multiplier', 'weights', 'local_anchor', 'compliance')
# the outputs that carry the load (merge and projection); a held row shows none
_LOAD_OUTPUTS = frozenset((*coupling_wrench_merge.BINDING.writes, *coupling_generalized_load.BINDING.writes))


def _nonfinite(value, valid):
    """(env,) bool: a NaN or an Inf in ``value`` on a slot where ``valid`` ((env, slot) bool) holds."""
    value = np.asarray(value)
    valid = np.asarray(valid).astype(bool)
    if not valid.size:
        return np.zeros(len(valid), bool)
    finite = np.isfinite(value).reshape(*valid.shape, -1).all(axis=-1)
    return (valid & ~finite).any(axis=tuple(range(1, valid.ndim)))


def diverged(snapshot):
    """(env,) bool: the environments in which a valid PBD node holds a NaN or an Inf in its position, velocity or
    inverse mass, the PBD distance history a non-finite multiplier on a valid slot, or the kept link history
    (``joint_pbd_old_*``) a non-finite multiplier, weight, anchor or compliance on a valid link.

    ``snapshot`` is the step batch, the link state (``step_extension.read_state(sim, 'coupling')``) or the mapping
    ``sim.solver('coupling').read()`` returns (PBD node state without the ``pbd_`` prefix). On trainium the link
    state is the resident program's (``pr_*`` fields, :func:`_resident_diverged`); the same rule applies to it.
    """
    if isinstance(snapshot, Mapping) and 'pr_valid' in snapshot:
        return _resident_diverged(snapshot)
    if isinstance(snapshot, Mapping):
        def get(name):
            return snapshot[name] if name in snapshot else snapshot[name.removeprefix('pbd_')]
    else:
        def get(name):
            return getattr(snapshot, name)

    valid = get('pbd_valid')
    rows = _nonfinite(get('pbd_position'), valid) | _nonfinite(get('pbd_velocity'), valid)
    rows |= _nonfinite(get('pbd_inv_mass'), valid)
    rows |= _nonfinite(get('pbd_history_multiplier'), get('pbd_history_valid'))
    kept = get(_key('old_valid'))
    for name in _KEPT_REALS:
        rows |= _nonfinite(get(_key('old_' + name)), kept)
    return rows


def _kept_columns(width):
    """``(columns, solved)`` of a kept link record of the trainium program (``pr_old``, packed by
    ``pbd_rigid_resident._snapshot``) of ``width`` nodes per link: the real columns a kept link must hold finite
    (the node weights, the local anchor, the compliance and the multiplier) and the column of its solved flag.

    The record is identity (8), rigid_id (4), ``width`` times node_id (4) and weight (1), local_anchor (3),
    compliance (1), solved (1) and multiplier (3). The identity words are exact small floats. Kept here, on the
    host, so :func:`diverged` reads the program's state without the NKI toolchain."""
    base = 12 + 5 * width
    weights = tuple(12 + 5 * slot + 4 for slot in range(width))
    return (*weights, base, base + 1, base + 2, base + 3, base + 5, base + 6, base + 7), base + 4


def _resident_diverged(state):
    """(env,) bool: :func:`diverged` of the trainium program's link state ``state`` (a mapping of ``pr_*`` fields).

    The nodes are ``pr_valid``, ``pr_position``, ``pr_velocity`` and ``pr_inv_mass``; the PBD distance history is
    ``pr_distance_old_multiplier`` on ``pr_distance_old_valid``; the kept link history is ``pr_old``, one record
    per link (:func:`_kept_columns`): a link is kept where its solved flag is at least 0.5. A slot or
    a link that is not valid does not count, as the program's hold leaf does not count it.
    """
    def flag(name):
        value = np.asarray(state[name])
        return value.reshape(*value.shape[:2], -1)[..., 0] != 0

    valid = flag('pr_valid')
    rows = np.zeros(len(valid), bool)
    for name in ('pr_position', 'pr_velocity', 'pr_inv_mass'):
        rows |= _nonfinite(state[name], valid)
    rows |= _nonfinite(state['pr_distance_old_multiplier'], flag('pr_distance_old_valid'))
    old = np.asarray(state['pr_old'])
    columns, solved = _kept_columns((old.shape[-1] - 20) // 5)
    rows |= _nonfinite(old[..., list(columns)], old[..., solved] >= .5)
    return rows


def _held(data):
    """(env,) bool: the enabled rows the step holds: :func:`diverged`, or a non-finite body field of ``_BODIES``."""
    bad = diverged(data)
    for name in _BODIES:
        value = np.asarray(getattr(data, name))
        bad = bad | ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    return bad & np.asarray(data.pbd_enabled, bool)


def _step(model, data, launch=None, group=1):
    """One coupled step. Holds a diverged row (module docstring)."""
    config = _config(model)
    _check_one_table(data)
    if launch is None:
        from neuron_sim.rigid.integrators.integrate_euler import reference as euler

        free = euler.run(model, data)
    else:
        from neuron_sim.rigid.integrators.integrate_euler import kernel as euler
        from neuron_sim.pbd.core import pbd_step_entry

        free = _launch(euler.build(model, group), data, launch)
    held = _held(data)
    # a held row steps as a disabled one: its nodes and bodies are left to the free motion
    stepped = data.replace(pbd_enabled=data.pbd_enabled & ~held) if held.any() else data
    rows = np.flatnonzero(stepped.pbd_enabled)
    updates = {_key(name): np.zeros_like(getattr(data, _key(name))) for name in _OUTPUT}
    for name in ('claimed_slot', 'source_body_id', 'projected_source_id'):
        updates[_key(name)].fill(-1)
    for name in _IDS:
        key = _key('old_' + name)
        updates[key][:] = getattr(data, key)
    if held.any():
        # A held row keeps its link history: the outputs the step reads back (the old_ history). The step only
        # writes its other outputs, so the batch carries no kept value for them (zeros on cpu and simulator); they
        # stay at a disabled row's values (zero, -1 for the slot and source IDs) and the load shows none.
        ids = {'old_' + name for name in _IDS}
        reads = set(BINDING.reads)
        for name in _OUTPUT:
            key = _key(name)
            if name not in ids and name not in _LOAD_OUTPUTS and key in reads:
                updates[key][held] = getattr(data, key)[held]

    def advance(state):
        if state.plan.mode == 'frame':
            continuing = state.data['history_valid'].any(axis=1)
            if continuing.any():
                prior = step_pbd._unpack(data, rows[continuing])
                prior['distance_valid'] |= prior['history_valid']
                previous = pbd_step_state.StepState(state.plan, prior, committed=True)
                current = pbd_step_state.StepState(state.plan, {name: value[continuing]
                                                               for name, value in state.data.items()})
                bound = pbd_rigid_ports.bind_distance(current, previous)
                for name in pbd_step_state.STATE:
                    state.data[name][continuing] = bound.data[name]
            else:
                state = pbd_rigid_ports.bind_distance(state)
        if launch is None:
            advanced = step_pbd._reference(state)
        else:
            kernel = model.cache((__name__, 'nodes', group), lambda: pbd_step_entry.build(config.topology, group))
            advanced = kernel.run(state, launch)
        outputs = _joint(model, config, data, free, rows, state, advanced.data['position'], launch, group)
        for name, value in outputs.items():
            target = updates[_key(name)]
            if target.dtype == np.uint32:
                target = target.view(np.uint64)[..., 0]
            if name in {'old_' + field for field in _IDS}:
                target[:] = value
            else:
                target[rows] = value
        for name in ('position', 'velocity'):
            advanced.data[name] = outputs[name].copy()
        return advanced

    nodes = step_pbd._advance(config.topology, stepped, advance)
    if held.any():
        _realign_held(data, updates, held)
    return nodes.replace(qpos=free.qpos, qvel=free.qvel, time=free.time, **updates)


def run(model, data):
    return _step(model, data)


def build(model, G=1):
    from neuron_sim.runtime import conv as _conv

    return _conv.LocalPlan(lambda data, launch: _step(model, data, launch, G))
