"""Model-local PBD advance.

The public route is sim.attach(ns.pbd.Options(...)) and sim.solver('pbd'), which build on the
declarations here. enable(sim, plan, **node_and_family_inputs) is the lower-level function: it
declares the same advance on a Sim with nothing else attached and gives no solver handle.
"""

from dataclasses import dataclass, field, replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, step_extension
from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_pbd",
    summary="Enable the model-local PBD advance on a simulation and read or change its state.",
    reference=(),
    kernel=(),
    static=(),
    host=("BINDING", "resident_config", "enable", "set_activity", "read_state", "run", "build"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)


def _key(name):
    return 'pbd_' + name


BINDING = Binding('step_pbd', (*map(_key, ports.AXES), 'pbd_enabled', 'pbd_groups'),
                  tuple(map(_key, ports.BINDING.writes)))


@dataclass(frozen=True)
class _Advance(step_extension.StepExtension):
    """The PBD advance. ``variant`` names an operator that replaces the projection of the plan's mode.

    ``variant_step(state, rows, inputs, carried, device)`` runs it on the bound step state of the
    stepped environments ``rows`` and returns the committed state and the new values of the declared
    fields ``variant_fields`` (unprefixed names); ``variant_inputs`` are its constants.
    """

    topology: ports.Plan = None
    variant: str | None = None
    variant_step: object = field(default=None, compare=False, repr=False)
    variant_inputs: object = field(default=None, compare=False, repr=False)
    variant_fields: tuple = ()


def _item(model):
    for item in step_extension.declarations(model):
        if isinstance(item, _Advance):
            return item
    raise ValueError('PBD is not enabled')


def _plan(model):
    return _item(model).topology


def _groups(plan, schedule, count):
    current = replace(plan, schedule=schedule)
    capacity = max(map(len, plan.schedule), default=0)
    if len(current.schedule) != len(plan.schedule) or any(len(row) > capacity for row in current.schedule):
        raise ValueError('incompatible PBD schedule capacity')
    codes = np.zeros((count, len(plan.schedule), capacity), np.int32)
    for index, sweep in enumerate(current.schedule):
        for slot, group in enumerate(sweep):
            codes[:, index, slot] = sum(1 << ports.FAMILIES.index(name) for name in group)
    return codes


def _pack(name, value):
    if name.endswith('_id'):
        return value.view(np.int32).reshape(*value.shape, 2)
    if name.endswith('_slot'):
        return value.astype(np.int32)
    return value


@dataclass(frozen=True)
class _Resident(_Advance):
    """One leaf of the resident PBD program, declared on a Trainium Sim.

    ``source`` is the ``_Advance`` the program was built from, so ``pbd_resident.build`` (and
    ``ops.run('pbd_resident', ...)``) can build the same program from a model that declares only leaves.
    """

    kernel: object = field(default=None, compare=False, repr=False)
    source: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class _Adapter:
    BINDING: Binding

    def build(self, model, G=1):
        if G != 1:
            raise ValueError('resident PBD requires G=1')
        return next(item.kernel for item in step_extension.declarations(model)
                    if isinstance(item, _Resident) and item.binding == self.BINDING)


def _resident_leaf(item, fields, leaf, path, reads, writes):
    from neuron_sim.runtime import conv as _conv

    signature = sha256(repr((reads, writes)).encode()).hexdigest()[:16]
    segment = f'step_{path}_{signature}'
    binding = Binding(segment, reads, writes)
    module = ops.label(segment, 'kernel')
    adapter = _Adapter(binding)
    if ops.provide(segment, 'kernel', adapter) != adapter:
        raise ImportError(f'conflicting PBD adapter: {module}')
    kernel = _conv.Kernel(segment, reads, writes, 1, leaf.instructions, leaf.sbuf_peak,
                          leaf.function, leaf.shapes, leaf.dtypes)
    return _Resident(binding, 'advance', tuple(fields), topology=item.topology, kernel=kernel, source=item)


def _resident_steps(model, item, *, local_reset=False):
    from neuron_sim.pbd.core import pbd_resident, pbd_step_entry

    program = pbd_resident.build(step_extension.with_extensions(model, item))
    names = {version: name for name, version in program.commits.items()}
    fields = list(item.state)
    for version in program.slots:
        if version not in names:
            spec = program.specs[version]
            name = names[version] = _key(version)
            kind = 'real' if spec.dtype == np.float32 else 'int'
            fields.append(layout.FieldSpec(name, spec.shape, kind, 'pbd', name))
    if local_reset:
        leaf = pbd_step_entry.reset_kernel(item.topology)
        fields.append(layout.FieldSpec('pbd_reset', (), 'bool', 'pbd', 'pbd_reset'))
        for spec in item.state:
            if 'entry_' + spec.name in leaf.writes:
                target = 'entry_' + spec.name
                names[spec.name] = target
                fields.append(replace(spec, name=target, put=target))
                if spec.name in ('pbd_position', 'pbd_velocity'):
                    seed = 'seed_' + spec.name
                    fields.append(replace(spec, name=seed, put=seed))
        yield _resident_leaf(item, fields, leaf, leaf.segment, leaf.reads, leaf.writes)
        fields = []
    for step in program.steps:
        leaf = step.kernel
        reads = tuple(names.get(step.inputs[key], step.inputs[key]) for key in leaf.input_names or leaf.reads)
        writes = tuple(names[step.outputs[key]] for key in leaf.output_names or leaf.writes)
        yield _resident_leaf(item, fields, leaf, step.path, reads, writes)
        fields = []


def _declaration(model, count, dtype, plan, *, enabled=None, timestep=None, old_outputs=None, **inputs):
    duration = dtype.type(model.opt.timestep)
    if timestep is not None and dtype.type(timestep) != duration:
        raise ValueError('PBD timestep differs from Sim timestep')
    state = ports.bind(plan, duration, **inputs)
    groups = _groups(plan, plan.schedule, count)
    fields = []
    initial = {}
    for spec in ports.FIELDS:
        name = _key(spec.name)
        value = _pack(spec.name, state.data[spec.name])
        fields.append(replace(spec, name=name, put=name, shape=value.shape[1:]))
        initial[name] = value
    fields.append(layout.FieldSpec('pbd_enabled', (), 'bool', 'pbd', 'pbd_enabled', zero=True))
    fields.append(layout.FieldSpec('pbd_groups', groups.shape[1:], 'int', 'pbd', 'pbd_groups'))
    if enabled is not None:
        initial['pbd_enabled'] = enabled
    for name, value in (old_outputs or {}).items():
        if name not in ports.SCRATCH:
            raise ValueError(f'not a PBD scratch output: {name}')
        target = state.data[name]
        if not isinstance(value, np.ndarray) or value.dtype != target.dtype or value.shape != target.shape:
            raise ValueError(f'invalid old output: {name}')
        if name.endswith('_slot') and (np.any(value < -1) or np.any(value > np.iinfo(np.int32).max)):
            raise ValueError(f'unrepresentable PBD slot: {name}')
        initial[_key(name)] = _pack(name, value)
    item = _Advance(BINDING, 'advance', tuple(fields), topology=plan)
    return item, dict(pbd_groups=groups, **initial)


def resident_config(model, plan, *, local_reset=False, **inputs):
    """Return public extension declarations and initial arrays for a Trainium step.

    With local_reset, each true pbd_reset row starts from the bound nodes
    without warm history. The caller supplies the mask on each frame.
    """
    count = len(inputs['position'])
    item, initial = _declaration(model, count, np.dtype(np.float32), plan, **inputs)
    if local_reset:
        if plan.mode not in ('mixed', 'frame'):
            raise ValueError('local reset requires mixed or frame mode')
        for name in ('pbd_position', 'pbd_velocity'):
            initial['seed_' + name] = initial[name].copy()
    return tuple(_resident_steps(model, item, local_reset=local_reset)), initial


def enable(sim, plan, *, enabled=None, timestep=None, old_outputs=None, **inputs):
    """Bind PBD step state inputs at the rigid timestep, including optional previous history.

    old_outputs seeds scratch fields by unprefixed name, in read_state shapes
    and dtypes. Disabled environments retain these values until advanced.
    """
    inputs.update(enabled=enabled, timestep=timestep, old_outputs=old_outputs)
    if sim._device == 'trn':
        extensions, initial = resident_config(sim._model, plan, **inputs)
        step_extension.enable(sim, *extensions, **initial)
        return
    item, initial = _declaration(sim._model, sim._data.nenv, sim._data.dtype, plan, **inputs)
    role = 'reference' if sim._device == 'reference' else 'kernel'
    this = ops.own_module(__name__)
    if ops.provide(BINDING.segment, role, this) is not this:
        raise ImportError(f'conflicting PBD adapter: {ops.label(BINDING.segment, role)}')
    step_extension.enable(sim, item, **initial)


def set_activity(sim, *, schedule=None, enabled=None, **families):
    """Change shared groups or per-environment boolean masks without advancing the clock.

    A mask may be any array-like of bools (a list included) in the field's shape.
    """
    plan = _plan(sim._model)
    updates = {}
    if schedule is not None:
        updates['pbd_groups'] = _groups(plan, schedule, sim._data.nenv)
    if families.keys() - set(ports.FAMILIES):
        raise ValueError('unknown PBD family')
    masks = {_key(name + '_valid'): value for name, value in families.items()}
    if enabled is not None:
        masks['pbd_enabled'] = enabled
    for name, value in masks.items():
        shape = ((sim._data.nenv, *sim._data.fields[name][0]) if sim._adapter else getattr(sim._data, name).shape)
        value = np.asarray(value)
        if value.dtype != np.bool_ or value.shape != shape:
            raise ValueError(f'invalid mask: {name}; expected a bool array of shape {shape}, '
                             f'got {value.dtype} {value.shape}')
        updates[name] = value.copy()
    if sim._adapter:
        sim.write(**updates)
    else:
        sim._data = sim._data.replace(**updates)


def _unpack(data, rows):
    values = {}
    for name in ports.AXES:
        value = getattr(data, _key(name))[rows].copy(order='C')
        if name.endswith('_id'):
            value = value.view(np.int64)[..., 0]
        elif name.endswith('_slot'):
            value = value.astype(np.int64)
        values[name] = value
    return values


def read_state(sim):
    """Return an independent snapshot in the original PBD step state shapes and dtypes."""
    _plan(sim._model)
    if sim._adapter:
        return _unpack(SimpleNamespace(**sim.read(*map(_key, ports.AXES))), slice(None))
    return _unpack(sim._data, slice(None))


def _frame_input(plan, values):
    """The uncommitted step input the advance builds from committed node state ``values`` (a mapping of the
    ``pbd_step_state.AXES`` arrays, as :func:`read_state` returns them; changed in place).

    The step starts where the last one ended (``original_position`` is the current position), its scratch is
    cleared, and it keeps a distance history only on a valid constraint of a plan that warm starts (or batches)
    with iterations.
    """
    for name in ports.SCRATCH:
        values[name].fill(-1 if name.endswith('_slot') else 0)
    values['original_position'][:] = values['position']
    keep = values['history_valid'] & values['distance_valid']
    if not plan.iterations or not (plan.warm_start or plan.mode == 'batch'):
        keep.fill(False)
    values['history_valid'][:] = keep
    for name in ('history_slot', 'history_multiplier', 'history_compliance'):
        values[name][~keep] = -1 if name == 'history_slot' else 0
    return ports.StepState(plan, values)


def _advance(plan, data, execute, item=None, device='reference'):
    rows = np.flatnonzero(data.pbd_enabled)
    if not len(rows):
        return data
    if plan.schedule:
        schedule = tuple(tuple(tuple(name for bit, name in enumerate(ports.FAMILIES) if code & (1 << bit))
                               for code in sweep) for sweep in data.pbd_groups[0])
        plan = replace(plan, schedule=schedule)
    state = _frame_input(plan, _unpack(data, rows))
    state.validate()
    changed = {}
    if item is None or item.variant is None:
        result = execute(state)
    else:
        carried = {name: getattr(data, _key(name))[rows].copy() for name in item.variant_fields}
        result, changed = item.variant_step(state, rows, item.variant_inputs, carried, device)
    updates = {}
    for name in ports.BINDING.writes:
        value = getattr(data, _key(name)).copy()
        value[rows] = _pack(name, result.data[name])
        updates[_key(name)] = value
    for name, new in changed.items():
        if name in item.variant_fields:
            value = getattr(data, _key(name)).copy()
            value[rows] = new
            updates[_key(name)] = value
    return data.replace(**updates)


def _reference(state):
    from neuron_sim.pbd.core.pbd_batch_state import reference as batch
    from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
    from neuron_sim.pbd.core.pbd_distance_step.reference import pbd_distance_step
    from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory, pbd_frame_history
    from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import ScheduleFamily, pbd_mixed_schedule

    plan, values = state.plan, state.data
    step = values['timestep'][0]
    nodes = {name: values[name] for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')}
    edges = dict(endpoints=plan.endpoints('distance'), rest_length=values['distance_rest'],
                 constraint_valid=values['distance_valid'], iterations=plan.iterations)
    soft = values['distance_compliance']
    if plan.mode == 'mixed':
        families = {name: ScheduleFamily(plan.endpoints(name), values[name + '_rest'],
                                         values[name + '_compliance'], values[name + '_valid'])
                    for name in ports.FAMILIES}
        result = pbd_mixed_schedule(step, **nodes, **families, schedule=plan.schedule)
    elif plan.mode == 'distance':
        result = pbd_distance_step(step, **nodes, **edges)
    elif plan.mode == 'compliant':
        result = pbd_compliant_step(step, **nodes, **edges, compliance=soft, substeps=plan.substeps)
    elif plan.mode == 'batch':
        binding = batch.Binding(plan.node_id, values['position'][0], values['velocity'][0], values['inv_mass'][0],
                                values['distance_id'][0], edges['endpoints'], edges['rest_length'][0], soft[0])
        old = batch.BatchState(binding, values['position'], values['velocity'], values['history_multiplier'],
                               values['history_valid'], values['history_timestep'])
        result = batch.advance(old, step, values['acceleration'], plan.iterations,
                               constraint_valid=edges['constraint_valid'])
    else:
        history = None
        active = values['history_valid']
        if active.any():
            duration = values['history_timestep'][active.any(axis=1)][0]
            history = FrameHistory(duration, values['distance_id'], edges['endpoints'], edges['rest_length'],
                                   values['history_compliance'], active, values['history_multiplier'])
        result = pbd_frame_history(step, **nodes, **edges, compliance=soft, constraint_id=values['distance_id'],
                                   history=history, warm_start=plan.warm_start)
    return ports.commit(state, result)


def run(model, data):
    item = _item(model)
    return _advance(item.topology, data, _reference, item, 'reference')


def build(model, G=1):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.pbd.core import pbd_step_entry

    item = _item(model)
    plan = item.topology
    if item.variant is not None:
        return _conv.LocalPlan(lambda data, launch: _advance(plan, data, None, item, 'sim'))
    kernel = pbd_step_entry.build(plan, G)

    def dispatch(data, launch):
        return _advance(plan, data, lambda state: kernel.run(state, launch))

    return _conv.LocalPlan(dispatch)
