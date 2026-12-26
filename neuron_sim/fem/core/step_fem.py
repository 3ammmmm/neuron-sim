"""Opt-in tetrahedral advance for Sim. Choose elastic loads or mixed history once.

ELASTIC_TERMS and HISTORY_TERMS are the same advances with the term state of
``fem_step_state.TERM_FIELDS`` declared, on the host only (the reference; on sim as a host
``plan.Implementation``). The elastic one adds
``external_force`` to the consistent body load, sets it to zero, and runs the
stress option that ``model.stat[ADVANCE_KEY]`` names in place of the StVK stress,
the nodal option in place of the node update, or the advance option in place of
the whole elastic advance.
"""

from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType, ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout, plan, step_extension
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="step_fem",
    summary="Enable the tetrahedral FEM advance on a simulation with elastic loads or mixed material history.",
    reference=(),
    kernel=(),
    static=(),
    host=("ELASTIC", "HISTORY", "ELASTIC_TERMS", "HISTORY_TERMS", "TERM_ITEMS", "ADVANCE_KEY", "STREAM_KEY",
          "Advance", "resident_extensions", "enable", "set_acceleration"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="host",
)


def _extension(name, ports, fields=state.FIELDS):
    """The Sim advance validates the entire FEM state record, including non-device fields."""
    extra = tuple(spec.name for spec in fields if spec.name not in ports.reads + ports.writes)
    binding = Binding(name, ports.reads + extra, ports.writes)
    return step_extension.StepExtension(binding, 'advance', fields, exclusive='fem')


ELASTIC = _extension('step_fem_elastic', state.BINDING)
HISTORY = _extension('step_fem_history', state.HISTORY_BINDING)
_TERM_WRITES = ('temperature',) + tuple(spec.name for spec in state.TERM_FIELDS if spec.kind == 'real')
_ELASTIC_TERM_PORTS = Binding(state.BINDING.segment, state.BINDING.reads + _TERM_WRITES,
                              state.BINDING.writes + _TERM_WRITES)
ELASTIC_TERMS = _extension('step_fem_elastic_terms', _ELASTIC_TERM_PORTS, state.FIELDS + state.TERM_FIELDS)
HISTORY_TERMS = _extension('step_fem_history_terms', state.HISTORY_BINDING, state.FIELDS + state.TERM_FIELDS)
TERM_ITEMS = (ELASTIC_TERMS, HISTORY_TERMS)
ADVANCE_KEY = 'fem_advance'
# Partitions per environment of the wide elastic step (``fem_resident``'s wide stages), for a mesh whose step
# does not fit one SBUF partition; and the fill of the wide fields that pad with a value, not with element 0.
_WIDE_PARTITIONS = 128
_WIDE_FILLS = MappingProxyType({'valid': 0.})
# ``model.stat`` key of the streamed elastic step: the ``fem_stream_layout.Blocks`` (a plain tuple) of a mesh whose
# wide stages do not fit one SBUF partition either. A model without it runs the wide stages at P = 128.
STREAM_KEY = 'fem_stream'


@dataclass(frozen=True, eq=False)
class Advance:
    """What the terms advance runs, kept in ``model.stat[ADVANCE_KEY]``.

    sizes            the term model sizes (``nfem_cavity``, ``nfem_pair``, ``nfem_branch``).
    initial          initial values of term fields by name (``fem_step_state.term_initial``).
    stress           the ``Options.stress`` operator name, or None for the StVK stress.
    stress_entry     its host glue: ``entry(inputs, **stress_constants)`` returns ``element_force``,
                     ``strain``, ``second_piola``, ``first_piola`` and the term fields it advances.
    stress_constants the constants of ``ns.ops.Use`` for the stress option.
    nodal            the ``Options.nodal`` operator name, or None for ``fem_nodal_step``.
    nodal_entry      its host glue: ``entry(inputs, **nodal_constants)`` returns ``position``,
                     ``velocity`` and ``reaction`` in place of the node update.
    nodal_constants  the constants of ``ns.ops.Use`` for the nodal option.
    advance          the ``Options.advance`` operator name, or None for the explicit elastic advance.
    advance_entry    its host glue: ``entry(inputs, **advance_constants)`` returns the declared fields
                     it advances; the other fields keep their values.
    advance_constants the constants of ``ns.ops.Use`` for the advance option.

    Every entry finds the device to run its operator on in ``inputs['device']``: ``'reference'``
    on device cpu, ``'sim'`` on device simulator.
    """

    sizes: dict = field(default_factory=dict)
    initial: dict = field(default_factory=dict)
    stress: str | None = None
    stress_entry: object = None
    stress_constants: dict = field(default_factory=dict)
    nodal: str | None = None
    nodal_entry: object = None
    nodal_constants: dict = field(default_factory=dict)
    advance: str | None = None
    advance_entry: object = None
    advance_constants: dict = field(default_factory=dict)


def _build(model, G=1, *, history):
    from neuron_sim.fem.core import fem_step_entry

    return fem_step_entry.build(model.cast(np.float32), G, history=history)


def _run(model, data, *, history, terms=False, device='reference'):
    state._check_dt(data)     # dt is written between steps through Solver.write, after _prepare checked it
    if terms and not history:
        return _elastic_terms(model, data, device)
    if history:
        from neuron_sim.fem.core.fem_batch_state import reference as fem_batch_state

        batch = fem_batch_state.FemBatch(data.nenv, data.dtype, **state.batch_fields(model, data))
        return state.batch_outputs(model, data, fem_batch_state.step(batch, state.batch_dt(data)))
    from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step

    return state.elastic_outputs(data, fem_elastic_step(**state.elastic_inputs(model, data)))


def _variant_outputs(name, outputs):
    """The outputs of a nodal or advance option, checked against the declared fields it may write."""
    outputs = dict(outputs)
    unknown = sorted((set(outputs) - set(_ELASTIC_TERM_PORTS.writes)) | (set(outputs) & {'external_force'}))
    if unknown:
        raise ValueError(f'{name}: outputs outside the fields it advances: {", ".join(unknown)}')
    return outputs


def _variant_entry(model, data, inputs, load, mass_load, device, **extra):
    """What the glue of a nodal or advance option reads: the advance inputs, the term state, the
    temperature, the material slots, the consistent body load plus ``external_force`` (``nodal_load``)
    and the lumped masses (``nodal_mass``, ``inv_mass``), and the ``device`` its operator runs on."""
    return {**inputs, **{spec.name: getattr(data, spec.name) for spec in state.TERM_FIELDS},
            'device': device, 'temperature': data.temperature, 'material_index': model.material_index,
            'nodal_load': load, 'nodal_mass': mass_load.nodal_mass, 'inv_mass': mass_load.inv_mass, **extra}


def _elastic_terms(model, data, device='reference'):
    """The elastic advance with ``external_force`` added to the body load and the step options.

    With no option and zero ``external_force`` it computes what ``fem_elastic_step`` computes.
    A stress option replaces the StVK element force; the viscous force stays. The reported
    ``nodal_load`` includes ``external_force``; ``internal_force`` excludes it. A nodal option
    replaces the position, velocity and reaction of ``fem_nodal_step`` (whose assembly of
    ``internal_force`` and ``total_force`` stays). An advance option replaces all of it: the fields
    it returns are written, every other field keeps its value, and ``external_force`` is set to zero.

    ``device`` is where the option glue runs its operator (``inputs['device']``): ``'reference'`` on
    device cpu, ``'sim'`` on device simulator, so an option launches its kernel in the simulator. The
    rest of the advance (viscous force, StVK stress, mass load, node update) is the NumPy reference.
    """
    from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
    from neuron_sim.fem.core.fem_mass_load.reference import fem_mass_load
    from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
    from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
    from neuron_sim.fem.material.fem_first_piola import fem_first_piola
    from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
    from neuron_sim.fem.material.fem_viscous_force.reference import fem_viscous_force

    config = model.stat.get(ADVANCE_KEY) or Advance()
    inputs = state.elastic_inputs(model, data)
    reference, tets, valid, fixed = (inputs[name] for name in ('reference', 'tets', 'valid', 'fixed'))
    position, velocity = inputs['position'], inputs['velocity']
    terms = {name: getattr(data, name).copy() for name in _TERM_WRITES}
    if config.advance is not None:
        mass_load = fem_mass_load(reference, tets, inputs['density'], inputs['acceleration'], valid, fixed)
        entry = _variant_entry(model, data, inputs, mass_load.nodal_load + data.external_force, mass_load, device)
        values = {name: getattr(data, name) for name in _ELASTIC_TERM_PORTS.writes}
        values.update(_variant_outputs(config.advance, config.advance_entry(entry, **config.advance_constants)))
        values['external_force'] = np.zeros_like(data.external_force)
        return state._commit(data, _ELASTIC_TERM_PORTS, values)
    viscous = fem_viscous_force(reference, tets, position, velocity, inputs['bulk'], inputs['shear'], valid)
    if config.stress is None:
        strain = fem_green_strain(viscous.gradient, valid)
        second = fem_stvk_stress(strain, inputs['lame_lambda'], inputs['lame_mu'], valid)
        first = fem_first_piola(viscous.gradient, second, valid)
        elastic_force = fem_element_force(reference, tets, first, valid)
    else:
        entry = {**inputs, **terms, 'material_index': model.material_index, 'device': device}
        variant = dict(config.stress_entry(entry, **config.stress_constants))
        strain, second, first, elastic_force = (variant.pop(name) for name in (
            'strain', 'second_piola', 'first_piola', 'element_force'))
        unknown = sorted(set(variant) - set(terms))
        if unknown:
            raise ValueError(f'{config.stress}: outputs outside the term state: {", ".join(unknown)}')
        terms.update(variant)
    mass_load = fem_mass_load(reference, tets, inputs['density'], inputs['acceleration'], valid, fixed)
    load = mass_load.nodal_load + data.external_force
    nodal = fem_nodal_step(tets, elastic_force + viscous.element_force, valid, load, mass_load.inv_mass,
                           fixed, position, velocity, inputs['dt'])
    reaction = np.where(np.asarray(fixed)[..., None], -nodal.total_force, 0)
    values = dict(strain=strain, second_piola=second, first_piola=first, elastic_force=elastic_force,
                  viscous_force=viscous.element_force, reaction=reaction, **nodal._asdict())
    values.update({name: getattr(mass_load, name) for name in ('element_mass', 'element_load', 'inv_mass',
                                                             'nodal_mass')})
    terms['external_force'] = np.zeros_like(data.external_force)
    values.update(nodal_load=load, **terms)
    if config.nodal is not None:
        entry = _variant_entry(model, data, inputs, load, mass_load, device, internal_force=nodal.internal_force,
                               total_force=nodal.total_force, reaction=reaction)
        values.update(_variant_outputs(config.nodal, config.nodal_entry(entry, **config.nodal_constants)))
    return state._commit(data, _ELASTIC_TERM_PORTS, values)


def _resident_program(model, G=1):
    from neuron_sim.fem.core import fem_resident

    elastic = replace(model, stat={**model.stat, plan.EXTENSION_KEY: (ELASTIC,)})
    return fem_resident.build(elastic, G)


@dataclass(frozen=True, kw_only=True)
class _ResidentStage(plan.StepExtension):
    kernel: object = field(repr=False, compare=False)


def _leaf(model, G=1, *, segment):
    if G != 1:
        raise ValueError('expected G=1 for resident FEM')
    return next(item.kernel for item in plan.declarations(model)
                if isinstance(item, _ResidentStage) and item.binding.segment == segment)


def _wide_fields(fields, partitions):
    """``fields`` as stored for a step of ``partitions`` partitions per environment.

    With P = 1 the fields themselves. With P > 1 every per-node and per-element field is a ``"wide"`` field
    (``valid`` pads with 0, the others with copies of their first node or element), as the ports of the wide
    stages read and write them; ``env_id`` keeps one value per environment.
    """
    if partitions == 1:
        return fields
    return tuple(replace(spec, tile='wide', tile_fill=_WIDE_FILLS.get(spec.name)) if spec.shape else spec
                 for spec in fields)


def _partitions(mesh, device, history=False, advance=None):
    """Partitions per environment of the FEM step of ``mesh`` on ``device``: 1, or ``_WIDE_PARTITIONS``.

    The builder's rule (``build_fem._path_partitions``), so ``step_fem.enable`` and ``scene.build`` choose the
    same path for the same mesh: 1 (today's kernels, unchanged) unless the elastic step on the simulator or
    trainium does not fit one SBUF partition by the builder's count (``build_fem._step_bytes``, the bytes the
    kernels declare); then 128 partitions per environment: the wide stages of ``fem_resident`` when they fit
    (``build_fem._wide_step_bytes``), else the streamed stages (:func:`_stream_blocks`, which refuses a mesh
    beyond them). Material history and the terms advance keep one partition (history has no wide form; the terms
    advance runs on the host). ``device`` None (a caller that does not say) keeps 1.
    """
    if device not in ('sim', 'trn') or history or advance is not None:
        return 1
    from neuron_sim.deformables import build_fem

    return build_fem._path_partitions(mesh.ntet, mesh.nnode, device)


def _stream_blocks(mesh, nenv=None):
    """The ``fem_stream_layout.Blocks`` (a plain tuple) of the streamed stages for ``mesh`` at 128 partitions per
    environment, or None when the wide stages fit one partition (``build_fem._wide_step_bytes``).

    The builder's choice (``build_fem._stream_choice``): the first blocks whose five stage kernels fit one
    partition. Raises ``conv.CapacityError`` with the bytes when none fits (the mesh order spreads a group's
    corners over too many rows), or, with ``nenv``, when ``nenv`` environments do not fit the device memory of
    one NeuronCore (``build_fem._stream_hbm_bytes``). Both are checked before any kernel is built.
    """
    from neuron_sim.deformables import build_fem

    if build_fem._wide_step_bytes(mesh.ntet, mesh.nnode) <= build_fem._PARTITION_BYTES:
        return None
    blocks, stream, stages = build_fem._stream_choice(mesh.tets, mesh.nnode)
    message = None
    if blocks is None:
        message = build_fem._stream_sbuf_text(stream, stages)
    elif nenv is not None:
        message = build_fem._stream_hbm_text(mesh.ntet, mesh.nnode, nenv)
    if message is not None:
        from neuron_sim.runtime.conv import CapacityError     # nki: only the device paths reach here

        raise CapacityError(f'FEM mesh of {mesh.ntet:,} tetrahedra and {mesh.nnode:,} nodes: {message}')
    return tuple(blocks)


def _stream_of(mesh, data, partitions, stream):
    """The stream blocks ``_prepare`` records: ``stream`` None picks by size at 128 partitions
    (:func:`_stream_blocks`), False keeps the wide stages, a ``fem_stream_layout.Blocks`` (or tuple) is used as
    given (128 partitions only). Any other value (``True``, ``0``, a number) is a ValueError."""
    if stream is not None and stream is not False and not isinstance(stream, (tuple, list)):
        raise ValueError(f'stream must be None, False or fem_stream_layout.Blocks, got {stream!r}')
    if stream is False or (stream is None and partitions != _WIDE_PARTITIONS):
        return None
    if stream is None:
        return _stream_blocks(mesh, data.nenv)
    if partitions != _WIDE_PARTITIONS:
        raise ValueError(f'the streamed FEM stages need {_WIDE_PARTITIONS} partitions per environment, got '
                         f'{partitions}')
    from neuron_sim.fem.core import fem_stream_layout

    return tuple(fem_stream_layout._blocks(stream))


def _resident_items(model):
    """Expose the ordered resident leaves as single-kernel step-extension advances.

    The fields are stored as the leaves read them: wide fields when ``model`` spans P > 1 partitions per
    environment (``layout.partitions``).
    """
    program = _resident_program(model)
    strain = next(spec for spec in state.FIELDS if spec.name == 'strain')
    scratch = tuple(replace(strain, name=name, put=name) for name in ('gradient', 'gradient_rate'))
    fields = tuple(replace(spec, shape=layout.field_shapes(spec, model)[0]) for spec in state.FIELDS + scratch)
    fields = _wide_fields(fields, layout.partitions(model))
    items = []
    for index, leaf in enumerate(program.steps):
        kernel = leaf.kernel
        binding = Binding(kernel.segment, kernel.reads, kernel.writes)
        item = _ResidentStage(binding, 'advance', fields if not index else (), kernel=kernel,
                              exclusive='fem' if not index else None)
        items.append(item)
        _entry('trn', item)
    return tuple(items)


def _no_kernel(model, G=1):
    raise NotImplementedError('the FEM terms advance runs on the host (devices cpu and simulator); the FEM kernels and '
                              'the resident FEM program have no term state')


def _host(item):
    """``item`` (a terms advance) with its host form: on device sim the launcher runs it on the host.

    The advance itself runs on the host; the step options it calls launch their kernels in the simulator.
    """
    run = partial(_run, history=item is HISTORY_TERMS, terms=True, device='sim')
    return replace(item, implementation=plan.Implementation(item.binding, run, _no_kernel, host=True))


def _entry(device, item):
    """Expose a stateless module for the launcher's name-based import, never replace a segment."""
    role = 'reference' if device == 'reference' else 'kernel'
    if item in TERM_ITEMS and device != 'reference':
        raise NotImplementedError('the FEM terms advance runs on the host (devices cpu and simulator); the '
                                  'trainium FEM program has no term state')
    module = ModuleType(ops.label(item.binding.segment, role))
    module.BINDING = item.binding
    if device == 'reference':
        module.run = partial(_run, history=item in (HISTORY, HISTORY_TERMS), terms=item in TERM_ITEMS)
    elif device == 'trn':
        module.build = partial(_leaf, segment=item.binding.segment)
    else:
        module.build = partial(_build, history=item is HISTORY)
    if ops.provide(item.binding.segment, role, module).BINDING != item.binding:
        raise ValueError(f'conflicting FEM entry: {module.__name__}')


def _prepare(base, mesh, data, history, advance=None, *, device=None, partitions=None, stream=None):
    """The model with the mesh, and the initial fields; with ``advance`` also the term sizes and state.

    ``partitions`` (P, a divisor of 128) is the partitions per environment of the step, as the builder chose
    it (``ns.fem.Options(partitions=...)``); P > 1 needs the elastic advance without terms. When it is None, a
    ``device`` (``'sim'`` or ``'trn'``) picks it: 128 for a mesh whose elastic step does not fit one SBUF
    partition, else 1 (:func:`_partitions`). A model of P > 1 carries it under ``layout.PARTITIONS``, so the
    step runs the wide stages of ``fem_resident``; every other model is unchanged. At P = 128 a mesh whose wide
    stages do not fit one partition also carries its stream blocks under :data:`STREAM_KEY` and runs the
    streamed stages (``stream``: None picks by size, False keeps the wide stages, ``fem_stream_layout.Blocks``
    sets them; see :func:`_stream_of`).
    """
    state.validate(mesh, data)
    if not mesh.ntet:
        raise ValueError('expected nonempty tetrahedral mesh')
    if history:
        state.batch_dt(data)
    if np.any(data.env_id > np.iinfo(np.int32).max):
        raise ValueError('env_id must fit int32')
    sizes = {name: getattr(mesh, name) for name in ('nnode', 'ntet', 'nmaterial')}
    stat = dict(base.stat)
    if partitions is None:
        partitions = _partitions(mesh, device, history, advance)
    if isinstance(partitions, (bool, np.bool_)) or not isinstance(partitions, (int, np.integer)) \
            or partitions < 1 or 128 % partitions:
        raise ValueError(f'partitions per environment must divide 128, got {partitions!r}')
    partitions = int(partitions)
    if partitions > 1 and (history or advance is not None):
        raise ValueError(f'{partitions} partitions per environment need the elastic FEM advance without terms; '
                         'material history and the terms advance keep one partition (their kernels hold the whole '
                         'mesh in one SBUF partition and have no wide form; gravity and the material damping are '
                         'part of the elastic advance and run wide)')
    if partitions > 1:
        if stat.get(layout.PARTITIONS, partitions) != partitions:
            raise ValueError('FEM partitions per environment conflict with the model')
        stat[layout.PARTITIONS] = partitions
    asked = stream is not None and stream is not False
    blocks = _stream_of(mesh, data, partitions, stream) if partitions > 1 or asked else None
    if blocks is not None:
        if stat.get(STREAM_KEY, blocks) != blocks:
            raise ValueError('FEM stream blocks conflict with the model')
        stat[STREAM_KEY] = blocks
    if advance is not None:
        sizes.update({name: 0 for name in ('nfem_cavity', 'nfem_pair', 'nfem_branch')}, **advance.sizes)
        if ADVANCE_KEY in stat:
            raise ValueError('FEM model field conflict')
        stat[ADVANCE_KEY] = advance
    arrays = {spec.name: getattr(mesh, spec.name).copy() for spec in state.MODEL_FIELDS}
    if (sizes.keys() | arrays.keys()) & (base.sizes.keys() | base.arrays.keys()):
        raise ValueError('FEM model field conflict')
    model = replace(base, sizes={**base.sizes, **sizes}, arrays={**base.arrays, **arrays}, stat=stat)
    initial = {spec.name: getattr(data, spec.name) for spec in state.FIELDS}
    initial['env_id'] = data.env_id.astype(np.int32)
    if advance is not None:
        initial.update(state.term_initial(model, data, **advance.initial))
    return model, initial


def resident_extensions(base, mesh, data):
    """Return mesh-specialized advances and initial fields for step_extension.enable."""
    if data.dtype != np.float32:
        raise ValueError('resident FEM requires float32')
    model, initial = _prepare(base, mesh, data, False)
    return _resident_items(model), initial


def enable(sim, mesh, data, *, history=False):
    """Copy the shared mesh and batch into a fresh model with ordered FEM advances.

    On the simulator and trainium an elastic mesh whose step does not fit one SBUF partition runs the wide
    stages (128 partitions per environment, one environment per launch), or the streamed stages when the wide
    ones do not fit either; every other mesh runs today's kernels.
    """
    if sim._device == 'trn' and history:
        raise NotImplementedError('FEM material history requires device cpu or simulator')
    if plan.declarations(sim._model):
        raise ValueError('Sim extensions already enabled')
    if data.nenv != sim._data.nenv or data.dtype != sim._data.dtype:
        raise ValueError('FEM batch must match Sim environment count and precision')
    model, initial = _prepare(sim._model, mesh, data, history, device=sim._device)
    item = HISTORY if history else ELASTIC
    if sim._device == 'trn':
        model = step_extension.with_extensions(model, *_resident_items(model))
        launcher.set_recorder(sim._recorder)
    else:
        model = step_extension.with_extensions(model, item)
        _entry(sim._device, item)
    plan.build_plan(model)
    batch = step_extension.bind_batch(model, sim._data, **initial)
    sim._model, sim._data = model, batch
    if sim._device != 'trn':
        # The host reset table, as step_extension.enable keeps it: Sim.reset restores the FEM state of the
        # selected environments to these initial arrays (on trainium bind_batch keeps the device reset table).
        sim._step_initial = step_extension._host_initial((item,), initial)


def set_acceleration(sim, acceleration):
    """Replace the elastic body-load input without rebinding motion or material state."""
    name = step_extension.qualified_names(sim, 'fem').get('acceleration', 'acceleration')
    if sim._device == 'trn':
        items = plan.declarations(sim._model)
        if not any(getattr(item, 'exclusive', None) == 'fem' for item in items):
            raise ValueError('body loads require the elastic FEM advance')
        sim.write(**{name: acceleration})
        return
    if not any(getattr(item, 'binding', None) in (ELASTIC.binding, ELASTIC_TERMS.binding)
               for item in plan.declarations(sim._model)):
        raise ValueError('body loads require the elastic FEM advance')
    current = getattr(sim._data, name)
    if (not isinstance(acceleration, np.ndarray) or acceleration.shape != current.shape
            or acceleration.dtype != current.dtype):
        raise ValueError('acceleration must match the FEM batch shape and precision')
    sim._data = sim._data.replace(**{name: acceleration.copy()})
