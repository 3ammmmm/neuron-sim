"""Directional mobility with runtime loads and ideal joint locks."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class TaskEffectiveMass(NamedTuple):
    unit_direction: np.ndarray
    generalized_response: np.ndarray
    directional_response: np.ndarray
    effective_mass: np.ndarray
    reachable: np.ndarray


BINDING = Binding("task_effective_mass", ("mass", "jacobian", "direction", "dof_mask"), TaskEffectiveMass._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_EPS = float(np.finfo(np.float32).eps)


def _reduce(cx, op, tile):
    result = cx.temp(1, 1)
    rows, width = tile.shape
    source = _chol._pattern(cx, tile, 1, rows * width, 0, 1)
    _chol._binary(cx, op, result.ref(), source, None)
    return result


def _execute(slots, ops):
    for op, dst, left, right in ops:
        if op in ("minimum", "maximum", "total"):
            func = nl.min if op == "minimum" else (nl.max if op == "maximum" else nl.add)
            nisa.tensor_reduce(dst=_conv._view(slots, dst), data=_chol._ap(slots, left), op=func,
                               axis=(3,), engine=nisa.vector_engine)
        else:
            _chol.execute_ops(slots, ((op, dst, left, right),))


def _finite(cx, tile):
    exponent = cx.binary("mask_bits", tile, 0x7f800000)
    cx.issue("lt", exponent, exponent, float("inf"))
    valid = _reduce(cx, "minimum", exponent)
    cx.release(exponent)
    return valid


def _expand(cx, scalar, size):
    vector = cx.temp(size, 1)
    cx.issue("fill", vector, vector, 1.)
    cx.issue("mul_rows", vector, vector, scalar)
    return vector


def _normalize(cx, direction, unit):
    size = direction.shape[0]
    valid = _finite(cx, direction)
    mask = _expand(cx, valid, size)
    clean = cx.select(mask, direction, 0.)
    _release(cx, valid, mask)
    magnitude = cx.binary("abs", clean)
    peak = _reduce(cx, "maximum", magnitude)
    cx.release(magnitude)
    large = cx.binary("ge", peak, 2.**125)
    small = cx.binary("scale", clean, 2.**-24)
    shrink = _expand(cx, large, size)
    cx.issue("copy_if", clean, small, shrink)
    _release(cx, small, shrink)
    reduced = cx.binary("scale", peak, 2.**-24)
    cx.issue("copy_if", peak, reduced, large)
    _release(cx, reduced, large)
    positive = cx.binary("ge", peak, 2.**-149)
    safe = cx.select(positive, peak, 1.)
    denominator = _expand(cx, safe, size)
    scaled = emit_div(cx, clean, denominator)
    _release(cx, clean, denominator, peak, safe)
    squares = cx.binary("mul", scaled)
    length2 = _reduce(cx, "total", squares)
    safe = cx.select(positive, length2, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue("mul_rows", unit, scaled, inverse)
    _release(cx, positive, squares, length2, safe, inverse, scaled)


def _factor(cx, matrix, valid):
    size = matrix.shape[0]
    cutoff = cx.temp(size, 1)
    for index in range(size):
        cx.issue("scale", cutoff.rows(index, 1), matrix.rows(index, 1).cols(index), size * _EPS)
    inverse, failed = _chol.emit_factor(cx, matrix)
    cx.issue("lt", failed, failed, 1.)
    cx.issue("mul", valid, valid, failed)
    cx.release(failed)
    pivots = cx.temp(size, 1)
    for index in range(size):
        cx.issue("mul", pivots.rows(index, 1), matrix.rows(index, 1).cols(index))
    finite = _finite(cx, pivots)
    cx.issue("greater", pivots, pivots, cutoff)
    positive = _reduce(cx, "minimum", pivots)
    cx.issue("mul", valid, valid, finite)
    cx.issue("mul", valid, valid, positive)
    _release(cx, pivots, cutoff, finite, positive)
    return inverse


def _free_factor(cx, mass, mask, valid):
    size = mass.shape[0]
    work = cx.temp(size, size)
    block = _chol._pattern(cx, work, size, size, size, 1)
    _chol._binary(cx, "block_sub", block, _chol._pattern(cx, mass, size, size, size, 1),
                  _chol._pattern(cx, mass, size, size, 1, size))
    cx.issue("abs", work, work)
    cx.issue("le", work, work, 0.)
    symmetric = _reduce(cx, "minimum", work)
    cx.issue("mul", valid, valid, symmetric)
    cx.release(symmetric)
    identity = cx.binary("fill", mass, 0.)
    for index in range(size):
        entry = identity.rows(index, 1).cols(index)
        cx.issue("fill", entry, entry, 1.)
    rows = _expand(cx, valid, size)
    _chol._binary(cx, "broadcast_mul", block, _chol._pattern(cx, rows, size, size, 1, 0),
                  _chol._pattern(cx, rows, size, size, 0, 1))
    cx.release(rows)
    lower = cx.select(work, mass, identity)
    cx.release(_factor(cx, lower, valid))
    free = cx.binary("mul_rows", mask, valid)
    _chol._binary(cx, "broadcast_mul", block, _chol._pattern(cx, free, size, size, 1, 0),
                  _chol._pattern(cx, free, size, size, 0, 1))
    cx.issue("copy", lower, identity)
    cx.issue("copy_if", lower, mass, work)
    _release(cx, work, identity, free)
    return lower, _factor(cx, lower, valid)


def _load(cx, jacobian, unit, mask, valid):
    task, size = jacobian.shape
    terms = cx.temp(size, task)
    _chol._binary(cx, "broadcast_mul", _chol._pattern(cx, terms, size, task, task, 1),
                  _chol._pattern(cx, jacobian, size, task, 1, size), _chol._pattern(cx, unit, size, task, 0, 1))
    load = cx.temp(size, 1)
    noise = cx.temp(size, 1)
    cx.issue("sum_cols", load, terms)
    cx.issue("abs", terms, terms)
    cx.issue("sum_cols", noise, terms)
    cx.issue("scale", noise, noise, task * _EPS)
    free = cx.binary("mul_rows", mask, valid)
    rhs = cx.select(free, load, 0.)
    cx.issue("abs", load, rhs)
    cx.issue("greater", load, load, noise)
    resolved = _reduce(cx, "maximum", load)
    cx.issue("mul", valid, valid, resolved)
    _release(cx, terms, noise, free, load, resolved)
    return rhs


def emit(cx, model, constants):
    fields = cx.fields
    mobility, effective, valid = (fields[name] for name in BINDING.writes[2:])
    if "direction" in fields:
        _normalize(cx, fields["direction"], fields["unit_direction"])
    cx.issue("fill", mobility, mobility, 0.)
    cx.issue("fill", effective, effective, float("inf"))
    if "generalized_response" in fields:
        response = fields["generalized_response"]
        cx.issue("fill", response, response, 0.)
    if "jacobian" not in fields:
        cx.issue("fill", valid, valid, 0.)
        return
    mass, jacobian, mask = fields["mass"], fields["jacobian"], fields["dof_mask"]
    good_mass, good_jac = _finite(cx, mass), _finite(cx, jacobian)
    cx.issue("mul", valid, good_mass, good_jac)
    _release(cx, good_mass, good_jac)
    lower, inverse = _free_factor(cx, mass, mask, valid)
    load = _load(cx, jacobian, fields["unit_direction"], mask, valid)
    solution = _chol.emit_solve(cx, lower, inverse, cx.binary("copy", load))
    _release(cx, lower, inverse)
    finite = _finite(cx, solution)
    cx.issue("mul", valid, valid, finite)
    cx.release(finite)
    cx.issue("mul", load, load, solution)
    total = _reduce(cx, "total", load)
    cx.release(load)
    positive = cx.binary("greater", total, mobility)
    reciprocal = emit_recip_or(cx, total, positive, 0.)
    finite = _finite(cx, reciprocal)
    cx.issue("greater", positive, reciprocal, mobility)
    cx.issue("mul", valid, valid, positive)
    cx.issue("mul", valid, valid, finite)
    selected = cx.binary("mul_rows", mask, valid)
    cx.issue("copy_if", response, solution, selected)
    cx.issue("copy_if", mobility, total, valid)
    cx.issue("copy_if", effective, reciprocal, valid)
    _release(cx, solution, total, positive, reciprocal, finite, selected)


def build(m=None, G=1, *, nv=None, task=3):
    if m is not None:
        return m.cache((__name__, G, task), lambda: build(G=G, nv=m.nv, task=task))
    if any(type(size) is not int or size < 0 for size in (nv, task)):
        raise ValueError("expected nonnegative nv and task dimensions")
    cx = _conv.Context(G)
    shapes = ((nv, nv), (task, nv), (task, 1), (nv, 1), (task, 1), (nv, 1), (1, 1), (1, 1), (1, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, shapes, strict=True):
        if all(shape) and (task or name not in BINDING.reads):
            cx.fields[name] = cx.temp(*shape)
    inputs = tuple(name for name in BINDING.reads if name in cx.fields)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    indices = tuple(cx.fields[name].slot for name in outputs)
    emit(cx, m, ())
    slots_shape, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] = len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in slots_shape]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        result = []
        for index in indices:
            dtype = nl.int32 if index == indices[-1] else nl.float32
            out = nl.ndarray(slots_shape[index], dtype=dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    @nki.jit
    def kernel(mass, jacobian, direction, dof_mask):
        return launch((mass, jacobian, direction, dof_mask))

    @nki.jit
    def no_dofs(direction):
        return launch((direction,))

    @nki.jit
    def no_task():
        return launch(())

    function = no_task if not task else (kernel if nv else no_dofs)
    dtypes = tuple(np.int32 if name == "dof_mask" else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        function, slots_shape[:len(inputs)], dtypes, inputs, outputs)


def bind(mass, jacobian, direction, dof_mask):
    mass, jacobian, direction, dof_mask = map(np.asarray, (mass, jacobian, direction, dof_mask))
    if mass.ndim != 3 or mass.shape[1] != mass.shape[2] or mass.dtype != np.float32:
        raise ValueError("expected float32 mass (batch, nv, nv)")
    batch, nv = mass.shape[:2]
    if jacobian.ndim != 3 or jacobian.shape[::2] != (batch, nv) or direction.shape != jacobian.shape[:2]:
        raise ValueError("expected jacobian (batch, task, nv) and direction (batch, task)")
    if jacobian.dtype != np.float32 or direction.dtype != np.float32:
        raise ValueError("expected float32 jacobian and direction")
    if dof_mask.shape != (batch, nv) or dof_mask.dtype != np.bool_:
        raise ValueError("expected boolean dof_mask (batch, nv)")
    return _Data(batch, np.float32, mass=mass, jacobian=jacobian, direction=direction, dof_mask=dof_mask,
                 unit_direction=np.empty_like(direction), generalized_response=np.empty((batch, nv), np.float32),
                 directional_response=np.empty(batch, np.float32), effective_mass=np.empty(batch, np.float32),
                 reachable=np.empty(batch, bool))


def task_effective_mass(mass, jacobian, direction, dof_mask):
    data = bind(mass, jacobian, direction, dof_mask)
    result = build(nv=data.mass.shape[1], task=data.direction.shape[1]).simulate(data)
    return TaskEffectiveMass(*(getattr(result, name) for name in BINDING.writes))
