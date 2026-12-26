"""G=1 Cartesian SPH on the public step_sph device fields, and the cell-sorted step of larger scenes.

:func:`build` gives the resident program of a scene: the single all-pairs leaf of ``step_sph`` (one SBUF partition
per environment), or, for a ``step_sph_sorted.Config`` (a scene ``build_sph`` gives the cell-sorted path), the
stage kernels of ``sph_wide_step`` in order at 128 partitions per environment (:func:`sorted_program`).
"""

from dataclasses import dataclass, replace
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.sph.core.step_sph import host as step_sph
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.runtime.plan import declarations
from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.boundary.sph_boundary import kernel as sph_boundary
from neuron_sim.sph.core import sph_step_entry, step_sph_sorted
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.sph.core.sph_batch_state import kernel as batch
from neuron_sim.types import Model, Option

OPERATOR = Operator(
    name="sph_resident",
    summary="Resident plan that runs the Cartesian SPH step on the device fields of the SPH extension.",
    reference=(),
    kernel=("build", "BINDING", "sorted_program", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

BINDING = step_sph.BINDING
_GROUPS = {
    'state': batch._GROUPS['state'],
    'reference': batch._GROUPS['reference'],
    'control': ('support', 'skin', 'dt', 'cache_smoothing_length', 'cache_skin'),
    'samples': ('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id'),
    'walls': ('wall_center', 'wall_vel', 'wall_omega'),
    'links': ('boundary_pair', 'boundary_pair_valid'),
}


def _bits(cx, kind, target, source, other=None):
    cx.ops.append((kind, target.ref(), source.ref(), other.ref() if other is not None else None))
    cx.instructions['Vector'] += 1


def _words(cx, packed, words, decode):
    """Two physical int32 words <-> four exactly representable float32 limbs."""
    low, high = (cx.temp(words.shape[0], 1, nl.int32) for _ in range(2))
    for index in range(2):
        word = words.cols(index)
        first, second = packed.cols(2 * index), packed.cols(2 * index + 1)
        if decode:
            cx.issue('copy', low, first)
            cx.issue('copy', high, second)
            _bits(cx, 'shl16', high, high)
            _bits(cx, 'join', word, low, high)
        else:
            cx.issue('mask_bits', low, word, 65535)
            _bits(cx, 'shr16', high, word)
            cx.issue('copy', first, low)
            cx.issue('copy', second, high)
    cx.release(low)
    cx.release(high)


def _transfer(cx, packed, names, ports, decode=False):
    offset = 0
    for name in names:
        tile = ports[name]
        width = 4 if name in batch._WIDE else tile.shape[1]
        block = packed.cols(offset, width)
        if name in batch._WIDE:
            _words(cx, block, tile, decode)
        elif decode:
            cx.issue('copy', tile, block)
        else:
            cx.issue('copy', block, tile)
        offset += width


def _execute(slots, ops):
    for instruction in ops:
        kind, target, source, other = instruction
        if kind in ('shr16', 'shl16'):
            nisa.tensor_scalar(dst=_conv._view(slots, target).view(nl.uint32),
                               data=_conv._view(slots, source).view(nl.uint32),
                               op0=nl.right_shift if kind == 'shr16' else nl.left_shift,
                               operand0=16, engine=nisa.vector_engine)
        elif kind == 'join':
            nisa.tensor_tensor(dst=_conv._view(slots, target), data1=_conv._view(slots, source),
                               data2=_conv._view(slots, other), op=nl.bitwise_or, engine=nisa.vector_engine)
        elif kind in ('equals_id', 'match_rows', 'route'):
            sph_boundary.execute_ops(slots, (instruction,))
        else:
            batch._execute(slots, (instruction,))


def _leaf(config, fields):
    cx = _conv.Context(1)

    def port(name):
        spec = fields['sph_' + name]
        rows = spec.shape[0] if spec.shape else 1
        return cx.temp(rows, prod(spec.shape[1:]), nl.float32 if spec.kind == 'real' else nl.int32)

    names = (*_GROUPS['state'], *_GROUPS['reference'], *_GROUPS['control'], 'external_force')
    if config.npair:
        names += ('cache_pair',)
    if config.nboundary_pair:
        names += (*_GROUPS['samples'], *_GROUPS['walls'], *_GROUPS['links'])
    inputs = {name: port(name) for name in names}
    packed = {'external_force': inputs['external_force']}
    for group, names in _GROUPS.items():
        if names[0] in inputs:
            width = sum(4 if name in batch._WIDE else inputs[name].shape[1] for name in names)
            packed[group] = cx.temp(inputs[names[0]].shape[0], width)
            _transfer(cx, packed[group], names, inputs)
        else:
            packed[group] = cx.temp(config.nwall, 3) if group == 'walls' and config.nwall else None
    if config.npair:
        packed['candidates'] = cx.binary('copy', inputs['cache_pair'])
    else:
        empty = packed['candidates'] = cx.temp(1, 2)
        cx.issue('fill', empty, empty, -1.)
    origin = tuple(map(float, np.float32(config.origin)))
    width, viscosity = float(np.float32(config.cell_size)), float(np.float32(config.viscosity))
    if not np.isfinite((*origin, width, viscosity)).all() or width <= 0:
        raise ValueError('invalid float32 SPH grid or viscosity')
    result = sph_step_entry._emit(cx, packed, config, origin, width, viscosity)
    outputs = {}
    for group in ('state', 'reference'):
        names = _GROUPS[group]
        outputs.update({name: port(name) for name in names})
        _transfer(cx, result.pop(group), names, outputs, decode=True)
    for name, tile in result.items():
        spec = fields['sph_' + name]
        if not prod(spec.shape):
            continue
        if spec.kind == 'real':
            outputs[name] = tile
        elif name in step_sph._WIDE:
            target = outputs[name] = cx.temp(tile.shape[0], 2 * tile.shape[1], nl.int32)
            for column in range(tile.shape[1]):
                word = tile.cols(column)
                cx.issue('copy', target.cols(2 * column), word)
                sign = target.cols(2 * column + 1)
                cx.issue('lt', sign, word, 0)
                cx.issue('scale', sign, sign, -1.)
        elif cx.dtypes[tile.slot] == nl.int32:
            outputs[name] = tile
        else:
            outputs[name] = batch._integer(cx, tile)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs.values())
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    count = len(inputs)

    @nki.jit
    def kernel(pos, vel, mass, temperature, smoothing, material, params, particle, generation, valid,
               cache_pos, cache_particle, cache_generation, cache_valid, support, skin, dt, old_support,
               old_skin, external, opt0=None, opt1=None, opt2=None, opt3=None, opt4=None, opt5=None,
               opt6=None, opt7=None, opt8=None, opt9=None):
        args = (pos, vel, mass, temperature, smoothing, material, params, particle, generation, valid,
                cache_pos, cache_particle, cache_generation, cache_valid, support, skin, dt, old_support,
                old_skin, external, opt0, opt1, opt2, opt3, opt4, opt5, opt6, opt7, opt8, opt9)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        values = []
        for index in indices:
            value = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[index])
            values.append(value)
        return tuple(values)

    reads = tuple('sph_' + name for name in inputs)
    writes = tuple('sph_' + name for name in outputs)
    return _conv.Kernel('sph_resident', reads, writes, 1, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:len(inputs)], dtypes[:len(inputs)])


def sorted_program(config):
    """The resident program of a cell-sorted SPH scene: the ``sph_wide_step`` stage kernels in ``STAGES`` order.

    The program of ``step_sph_sorted._plan``, the plan the trainium advance gives the launcher, built here in a
    scope of its own. Every leaf spans 128 partitions per environment. A stage reads the stored fields of the
    contract (``step_sph_sorted.fields``, laid out as the kernels read them) or the values an earlier stage wrote;
    the scratch tables (``sph_wide_step.static.SCRATCH``) are private values between the stages. The program
    commits every contract field a stage writes. ``resident_plan.build`` checks every port's shape, dtype and
    placement against the stored field.

    Parameters
    ----------
    config : step_sph_sorted.Config
        Sizes, cell grid and viscosity of the scene.

    Returns
    -------
    resident_plan.Program
        Leaves ``sort``, ``ranges``, ``lists``, ``density``, ``forces``; ``kernels`` holds their kernels.

    Raises
    ------
    TypeError
        ``config`` is not a ``step_sph_sorted.Config``.
    CapacityError
        A stage body does not fit one SBUF partition (``sph_wide_step.kernel.build``).
    ValueError
        ``config.pair_outputs``: the stage kernels do not write the pair forces.
    """
    from neuron_sim.runtime import layout as _layout

    if not isinstance(config, step_sph_sorted.Config):
        raise TypeError(f'expected a cell-sorted SPH Config, got {type(config).__name__}')
    kernels = step_sph_sorted._wide_kernels(config)
    stored = step_sph_sorted._wide_fields(step_sph_sorted.fields(config), kernels)
    fields = {spec.name.removeprefix('sph_'): replace(spec, name=spec.name.removeprefix('sph_'),
                                                      put=spec.name.removeprefix('sph_')) for spec in stored}
    scope = _layout.with_partitions(Model(Option(), {}, {}, {}, np.float32), kernels[0].partitions)
    scope.cache((resident.__name__, 'fields'), lambda: fields)
    _, _, plan = step_sph_sorted._plan(config, kernels)
    program = resident.build(scope, plan)
    return _SortedProgram(program.steps, program.specs, program.slots, program.commits, program.partitions,
                          kernels=kernels)


@dataclass(frozen=True, kw_only=True)
class _SortedProgram(resident.Program):
    """A ``resident_plan.Program`` of the cell-sorted step with its stage ``kernels`` in order."""

    kernels: tuple = ()


def _sorted_model_program(model, item):
    """The cell-sorted program of a model that declares ``item`` (a ``step_sph_sorted._Resident``).

    The inner plan is the one the launcher runs (``step_sph_sorted._plan``), expanded against the model's own
    field table (``launcher.resident_scope``), which also holds each port under its port name. An outer plan
    maps every port to the field the batch stores it as (``item.stored_as``: ``pos`` to ``sph_pos``), so the
    program's inputs and commits are the batch's own field names and :func:`bind` reads and commits them.
    """
    from neuron_sim.runtime import launcher

    stored = dict(item.stored_as)
    _, _, inner = step_sph_sorted._plan(item.config, item.kernels)
    inputs = {stored.get(port, port): stored.get(port, port) for port in inner.inputs}
    outputs = {stored.get(port, port): 'next_' + stored.get(port, port) for port in inner.outputs}
    stage = resident.Stage('advance', inner, {port: stored.get(port, port) for port in inner.inputs},
                           {port: outputs[stored.get(port, port)] for port in inner.outputs})
    plan = resident.Plan(inputs, {value: name for name, value in outputs.items()}, (stage,), outputs)
    program = resident.build(launcher.resident_scope(model, item.binding), plan)
    return _SortedProgram(program.steps, program.specs, program.slots, program.commits, program.partitions,
                          kernels=tuple(item.kernels))


def build(model):
    """Expand a private scope; never modify the caller's layout or cache.

    A ``step_sph_sorted.Config`` gives :func:`sorted_program`, whose fields carry the unprefixed contract names
    (``pos``, ``order``, ...). A model whose cell-sorted advance is declared (``build_sph`` on trainium) gives the
    same stages built over the model's own fields: the program reads and commits the fields the batch stores
    (``sph_pos``, ``sph_order``, ...), so :func:`bind` accepts the model's resident batch. The model must store
    its fields at the partitions of the stage kernels (``step_sph_sorted.prepare``).
    """
    if isinstance(model, step_sph_sorted.Config):
        return sorted_program(model)
    if not isinstance(model, step_sph.Config):
        item = next((item for item in declarations(model) if isinstance(item, step_sph_sorted._Resident)), None)
        if item is not None:
            return _sorted_model_program(model, item)
    if isinstance(model, step_sph.Config):
        config = model
        fields = {}
        for spec in step_sph._SPECS:
            name = 'sph_' + spec.name
            shape = field_shapes(spec, config)[0]
            if spec.name in step_sph._WIDE:
                shape += (2,)
            fields[name] = replace(spec, name=name, put=name, shape=shape)
    else:
        # On device trn the advance is declared under a per-config segment (step_sph._resident_advance),
        # so find it by type, as step_sph._config does, not by the host binding.
        advance = next((item for item in declarations(model) if isinstance(item, step_sph._Advance)), None)
        if advance is None:
            raise ValueError('SPH is not enabled')
        if advance.variants or (advance.kernel is None and advance.binding != BINDING):
            raise ValueError('resident SPH runs only the default step; the selected SPH variants run on the host')
        config = advance.config
        fields = {spec.name: spec for spec in advance.state}
    if not config.nparticle:
        raise ValueError('resident SPH requires at least one particle slot')
    scope = Model(Option(), {}, {}, {}, np.float32)
    scope.cache((resident.__name__, 'fields'), lambda: fields)
    leaf = _leaf(config, fields)
    inputs = {name: name for name in leaf.reads}
    outputs = {name: 'next_' + name for name in leaf.writes}
    stage = resident.Stage('advance', leaf, inputs, outputs)
    return resident.build(scope, resident.Plan(inputs, {value: name for name, value in outputs.items()},
                                               (stage,), outputs))


def bind(model, data):
    """Bind already-resident SPH fields of ``model`` (:func:`build`). Cursor and crossings stay in place.

    Works for the all-pairs model and for a model that declares the cell-sorted advance; the program's inputs and
    commits are the batch's stored field names in both cases.
    """
    return resident.Bound(build(model), data)
