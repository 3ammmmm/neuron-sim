"""Stable device-side row routing around the resident constraint solvers."""

from itertools import groupby

import nki.language as nl
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
from neuron_sim.solver.linesearch.solver_linesearch.kernel import _Arena, _Tile
from neuron_sim.solver.core.cone_step.static import BINDING, group_layout
from neuron_sim.types import SolverType

_ROWS = ('efc_J', 'efc_D', 'efc_aref', 'efc_frictionloss', 'efc_active')
_GROUP = ('contact_friction', 'contact_dim', 'contact_cand', 'contact_geom')
_KEY = ('efc_type', 'efc_id')
_INT = (*_KEY, *_GROUP[1:], 'efc_active', 'solver_niter', 'flags', 'overflow_count')


def _equals(value, index):
    return value.op('ge', int(index)) * value.op('le', int(index))


def _addresses(cx, model):
    """Inclusive scan of each owner mask gives the direction in incoming order."""
    rows = make_constraint_layout(model)
    count = rows.nefc_max
    address = cx.temp(count, 1)
    cx.issue('fill', address, address, -1.)
    arena = _Arena(cx)
    kind, owner = (_Tile(arena, cx.fields[name]) for name in _KEY)
    start = 0
    for (tag, index), entries in groupby(zip(rows.efc_type, rows.efc_id, strict=True)):
        width = sum(1 for _ in entries)
        match = _equals(kind, tag) * _equals(owner, index)
        rank = match.op('copy')
        distance = 1
        while width > 1 and distance < count:
            length = count - distance
            tail = rank.part(distance, length)
            updated = tail + rank.part(0, length)
            cx.issue('copy', tail.tile, updated.tile)
            arena.trim(0, (match, rank))
            distance *= 2
        cx.issue('copy_if', address, (rank + (start - 1)).tile, match.tile)
        start += width
        arena.trim(0)
    return address


def _identity(arena, fields, contacts, slot, dim):
    def read(name):
        return _Tile(arena, fields[name].rows(slot, 1))

    cand, geom = read('contact_cand'), read('contact_geom')
    valid = cand.op('fill', 0.)
    for (first, second, width), entries in contacts.candidates.items():
        if width != dim:
            continue
        forward = _equals(geom.col(0), first) * _equals(geom.col(1), second)
        reverse = _equals(geom.col(1), first) * _equals(geom.col(0), second)
        for _, start, length in entries:
            hit = cand.op('ge', start) * cand.op('lt', start + length)
            valid = valid + hit * (forward + reverse)
        arena.trim(0, (valid,))
    return valid * _equals(read('contact_dim'), dim)


def _assemble(cx, model, address):
    count = address.shape[0]
    arena = _Arena(cx)
    packed = arena.temp(count, model.nv + 4)
    ordered = cx.temp(*packed.tile.shape)
    fields = {}
    offset = 0
    for name in _ROWS:
        source = cx.fields[name]
        width = source.shape[1]
        cx.issue('copy', packed.tile.cols(offset, width), source)
        fields[name] = ordered.cols(offset, width)
        offset += width
    active = _Tile(arena, cx.fields['efc_active'])
    for row in range(count):
        take = _equals(_Tile(arena, address), row) * active
        values = take.where(packed, 0.).total()
        cx.issue('copy', ordered.rows(row, 1), values.tile)
        arena.trim(1)
    arena.trim(0)
    contacts = make_contact_layout(model)
    friction = cx.temp(contacts.ncon_max, 5)
    if contacts.ncon_max:
        cx.issue('fill', friction, friction, 0.)
    for slot, indices in enumerate(group_layout(model)[0]):
        width = int((indices >= 0).sum())
        if not width:
            continue
        start, dim = int(indices[0]), int(contacts.contact_dim[slot])
        valid = _identity(arena, cx.fields, contacts, slot, dim)
        enabled = _Tile(arena, fields['efc_active'].rows(start, width)).total()
        complete = valid * enabled.op('ge', width)
        block = ordered.rows(start, width)
        clean = complete.where(_Tile(arena, block), 0.)
        cx.issue('copy', block, clean.tile)
        if dim > 1:
            src = cx.fields['contact_friction'].rows(slot, 1).cols(0, dim - 1)
            _solver._issue(cx, 'commit', friction.rows(slot, 1).cols(0, dim - 1), src, complete.tile.ref())
        arena.trim(0)
    fields['contact_friction'] = friction
    mask = cx.temp(count, 1, nl.int32)
    cx.issue('copy', mask, fields['efc_active'])
    fields['efc_active'] = mask
    return fields, ordered


def _scatter(cx, address, force):
    arena = _Arena(cx)
    output = cx.temp(*force.shape)
    cx.issue('fill', output, output, 0.)
    for row in range(force.shape[0]):
        match = _equals(_Tile(arena, address), row)
        value = _Tile(arena, force.rows(row, 1)).expand(*force.shape)
        cx.issue('copy_if', output, value.tile, match.tile)
        arena.trim(0)
    return output


def emit(cx, model, constants):
    if not make_constraint_layout(model).nefc_max:
        solve_newton.emit(cx, model, constants)
        return
    address = _addresses(cx, model)
    original = cx.fields
    fixed, ordered = _assemble(cx, model, address)
    cx.fields = dict(original, **fixed)
    solve_newton.emit(cx, model, constants)
    cx.fields = original
    cx.release(ordered)
    cx.release(fixed['efc_active'])
    cx.release(fixed['contact_friction'])
    result = _scatter(cx, address, original['efc_force'])
    cx.issue('copy', original['efc_force'], result)
    cx.release(result)
    cx.release(address)


def _leaf(model, group, stage):
    count = make_constraint_layout(model).nefc_max
    slots = make_contact_layout(model).ncon_max
    sizes = dict.fromkeys((*_ROWS, *_KEY, 'efc_force'), (count, 1))
    sizes.update(dict.fromkeys(('qacc', 'qfrc_constraint', 'qfrc_smooth', 'qacc_warmstart', 'qacc_smooth'),
                               (model.nv, 1)))
    sizes.update(M=(len(model.M_colind), 1), efc_J=(count, model.nv), overflow_count=(1, layout._counter_count(model)),
                 contact_geom=(slots, 2), contact_dim=(slots, 1), contact_cand=(slots, 1), contact_friction=(slots, 5))
    cx = _conv.Context(group)
    reads, writes = BINDING.reads, BINDING.writes
    if stage == 'assemble':
        reads, writes = (*_ROWS, *_KEY, *_GROUP), (*_ROWS, 'contact_friction')
    elif stage == 'scatter':
        reads, writes = (*_KEY, 'efc_force'), ('efc_force',)
    for name in dict.fromkeys(reads + writes):
        cx.fields[name] = cx.temp(*sizes.get(name, (1, 1)), nl.int32 if name in _INT else nl.float32)
    sources = {key: cx.fields[key].slot for key in reads if all(cx.fields[key].shape)}
    if stage == 'assemble':
        fixed, _ = _assemble(cx, model, _addresses(cx, model))
        for key, tile in fixed.items():
            if all(tile.shape):
                cx.issue('copy', cx.fields[key], tile)
    elif stage == 'scatter':
        cx.fields['efc_force'] = _scatter(cx, _addresses(cx, model), cx.fields['efc_force'])
    else:
        emit(cx, model, {})
    targets = {key: cx.fields[key].slot for key in writes if all(cx.fields[key].shape)}
    cx.instructions['DMA'] = len(sources) + len(targets)
    function = solve_newton._leaf(tuple(cx.shapes), tuple(cx.dtypes), cx.peak, tuple(sources.values()),
                                  tuple(targets.values()), tuple(cx.ops))
    return _conv.Kernel(stage, reads, writes, group, cx.instructions, cx.peak, function,
                        tuple(cx.shapes[index] for index in sources.values()),
                        tuple(np.int32 if key in _INT else np.float32 for key in sources),
                        tuple(sources), tuple(targets))


def _launch(leaf, data, launch):
    chunks = {name: [] for name in leaf.output_names}
    for args in leaf.batches(data):
        for name, array in zip(chunks, launch(leaf, *args), strict=True):
            target = getattr(data, name)
            chunks[name].append(array.reshape(128 * leaf.G, *target.shape[1:]).astype(target.dtype, copy=False))
    # An empty batch (nenv=0) yields no chunks; its fields pass through as empty copies.
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] if parts else getattr(data, name).copy()
                           for name, parts in chunks.items()})


def _build(model, group):
    if model.opt.solver == SolverType.NEWTON:
        return _leaf(model, group, BINDING.segment)
    if model.opt.solver != SolverType.CG:
        raise NotImplementedError(f'cone_step: solver={model.opt.solver}')
    solver = solve_cg.build(model, group)
    if not make_constraint_layout(model).nefc_max:
        return solver
    assemble = _leaf(model, group, 'assemble')
    scatter = _leaf(model, group, 'scatter')

    def run(data, launch):
        fixed = _launch(assemble, data, launch)
        solved = solver.run(fixed, launch)
        result = _launch(scatter, solved, launch)
        return data.replace(**{name: getattr(result, name) for name in BINDING.writes})

    return _conv.LocalPlan(run)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def build_resident(m, G=1):
    """Use the public step's assembly and integration, with device-local row ownership."""
    from neuron_sim.runtime.fused import cone_step_resident

    if G != 1:
        raise ValueError('resident cone_step requires G=1')
    return m.cache((__name__, 'resident'), lambda: cone_step_resident._plan(m, solve_only=True))
