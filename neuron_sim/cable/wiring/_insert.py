"""Shared pieces of the cable step inserts: an operator that ``Options`` selects is emitted into the
fused cable program in place of the step operator it replaces, on the program's tiles of one chain."""

from math import isfinite

import numpy as np

from neuron_sim.runtime import conv as _conv


def number(operator, name, value, nonnegative=False):
    """``Options.parameters[operator][name]`` as a Python float, refused with the parameter and its value when
    it is a bool, not a real number, not finite, not finite in float32 (the precision of the cable program on
    every device) or, with ``nonnegative``, below zero."""
    from neuron_sim.errors import OptionsError

    kind = 'finite and nonnegative' if nonnegative else 'finite'
    where = f'Options.parameters[{operator!r}][{name!r}]'
    message = f'cable Options.parameters: {operator} parameter {name} must be {kind} ({where}), got {value!r}'
    if isinstance(value, (bool, np.bool_)):
        raise OptionsError(message)
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise OptionsError(message) from None
    if not isfinite(result) or (nonnegative and result < 0):
        raise OptionsError(message)
    with np.errstate(over='ignore'):
        if not np.isfinite(np.float32(result)):
            raise OptionsError(f'cable Options.parameters: {operator} parameter {name}={value!r} overflows float32, '
                               'the precision of '
                               f'the cable program ({where}); the largest value is {float(np.finfo(np.float32).max):g}')
    return result


def scalars(operator, parameters, required, defaults):
    """Check the scalar constants of ``operator`` given in ``Options.parameters`` and fill defaults."""
    from neuron_sim.errors import OptionsError

    unknown = set(parameters) - set(required) - set(defaults)
    if unknown:
        raise OptionsError(f'cable Options.parameters: {operator} takes no parameter {", ".join(sorted(unknown))}')
    missing = [name for name in required if name not in parameters]
    if missing:
        raise OptionsError(f'cable Options.parameters: {operator} needs Options.parameters[{operator!r}] '
                           f'{", ".join(missing)}')
    values = defaults | dict(parameters)
    return {name: number(operator, name, value, nonnegative=True) for name, value in values.items()}


def enabled(cx, starts, ends):
    """Edge mask of the axial step: the edge is enabled and both of its nodes are live."""
    fields = cx.fields
    mask = cx.binary('copy', fields['edge_enabled'])
    for indices in (starts, ends):
        valid = _conv.gather_static(cx, fields['node_valid'], indices)
        cx.issue('mul', mask, mask, valid)
        cx.release(valid)
    return mask


def constant(cx, like, value):
    """A tile shaped like ``like`` holding ``value``."""
    return cx.binary('fill', like, float(value))


def _engine(op):
    if op in (*_conv._ACTIVATIONS, 'recip_step', 'rsqrt_step'):
        return 'Scalar'
    return 'GpSimd' if op == 'rsqrt_exact' else 'Vector'


def unroll(cx, initial, start, stop, finish, rounds, passes):
    """Repeat an emitted loop in place: ``rounds`` times the ops ``[initial, start)``, then ``passes`` times
    ``[start, stop)``, then ``[stop, finish)``; the fused cable program runs a flat op list."""
    before, solve, after = cx.ops[initial:start], cx.ops[start:stop], cx.ops[stop:finish]
    for ops, extra in ((before + after, rounds - 1), (solve, passes * rounds - 1)):
        for op in ops:
            cx.instructions[_engine(op[0])] += extra
    cx.ops[initial:finish] = (before + solve * passes + after) * rounds


def hinges(cx, enabled, nnode):
    """Hinge mask of a chain of ``nnode`` rows: a live interior node whose two segments are both in the edge
    mask ``enabled``; the end rows are no hinge."""
    mask = cx.binary('copy', cx.fields['hinge_enabled'])
    for row in (0, nnode - 1):
        cx.issue('fill', mask.rows(row, 1), mask.rows(row, 1), 0.)
    if nnode > 2:
        middle = mask.rows(1, nnode - 2)
        cx.issue('mul', middle, middle, enabled.rows(0, nnode - 2))
        cx.issue('mul', middle, middle, enabled.rows(1, nnode - 2))
    return mask


def signed(operator, parameters, defaults):
    """Pop the signed scalar constants ``defaults`` of ``operator`` from ``parameters`` and check them."""
    values = {}
    for name, default in defaults.items():
        values[name] = number(operator, name, parameters.pop(name, default))
    return values
