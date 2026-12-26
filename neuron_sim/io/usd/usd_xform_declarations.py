"""Check one prim's static xformOpOrder without evaluating its transform."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_xform_declarations",
    summary="Check one prim's static xformOpOrder without evaluating its transform.",
    reference=(),
    kernel=(),
    static=(),
    host=("XformOp", "XformStack", "read_xform_declarations"),
    device_entry=None,
    status="chip",
    internal=False,
)

_RESET = '!resetXformStack!'
_INVERT = '!invert!'
_SHAPES = {
    'translate': (3,), 'scale': (3,), 'orient': (4,), 'transform': (4, 4),
    **{f'rotate{axes}': (3,) for axes in ('XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX')},
    **{f'{kind}{axis}': () for kind in ('rotate', 'translate', 'scale') for axis in 'XYZ'},
}


@dataclass(frozen=True)
class XformOp:
    index: int
    name: str
    source: str
    kind: str
    suffix: str
    inverse_of: int | None


@dataclass(frozen=True)
class XformStack:
    operations: tuple[XformOp, ...]
    reset_index: int | None
    pivot_groups: tuple[tuple[int, int], ...]


def _check_value(value, kind, inverse, location):
    try:
        data = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{location}: invalid numeric value') from error
    if data.shape != _SHAPES[kind] or data.dtype.kind not in 'iuf' or not np.isfinite(data).all():
        raise ValueError(f'{location}: expected finite numeric value of shape {_SHAPES[kind]}')
    if not inverse:
        return
    if kind.startswith('scale') and np.any(data == 0):
        raise ValueError(f'{location}: non-invertible zero scale')
    if kind == 'orient' and not data.any():
        raise ValueError(f'{location}: non-invertible zero quaternion')
    if kind == 'transform' and np.linalg.slogdet(data.astype(np.float64))[0] == 0:
        raise ValueError(f'{location}: non-invertible singular matrix')


def read_xform_declarations(attributes: Mapping[str, object]) -> XformStack:
    """Read decoded attributes; absent order is empty, unused attributes are ignored.

    This strict subset allows one leading reset and one inverse per preceding
    source. All indices refer to the original order, including the reset slot.
    Paired translations delimit nested or disjoint pivot groups in opening
    order, regardless of suffix. Orient values are flat real-first quaternions.
    Invalid declarations raise ValueError; no attribute values are retained.
    """
    if not isinstance(attributes, Mapping):
        raise TypeError('expected an attribute mapping')
    order = attributes.get('xformOpOrder', ())
    if isinstance(order, str | bytes) or not isinstance(order, Sequence | np.ndarray):
        raise ValueError('xformOpOrder must be a token array')
    if isinstance(order, np.ndarray) and order.ndim != 1:
        raise ValueError('xformOpOrder must be a one-dimensional token array')

    operations = []
    seen = {}
    pivots = {}
    reset_index = None
    for index, name in enumerate(order):
        location = f'xformOpOrder[{index}] {name!r}'
        if not isinstance(name, str):
            raise ValueError(f'{location}: expected a string token')
        if name == _RESET:
            if index != 0:
                raise ValueError(f'{location}: reset must occur once at the start')
            reset_index = index
            continue
        if name in seen:
            raise ValueError(f'{location}: duplicate of xformOpOrder[{seen[name]}]')
        source = name.removeprefix(_INVERT)
        prefix, _, tail = source.partition(':')
        kind, _, suffix = tail.partition(':')
        if prefix != 'xformOp' or kind not in _SHAPES or not all(part.isidentifier() for part in tail.split(':')):
            raise ValueError(f'{location}: invalid operation name or suffix')
        if source not in attributes:
            raise ValueError(f'{location}: missing source attribute {source}')
        inverse = source != name
        if inverse and name in attributes:
            raise ValueError(f'{location}: inverse attribute conflicts with {source}')
        if inverse and source not in seen:
            raise ValueError(f'{location}: no preceding forward operation for {source}')
        forward = seen[source] if inverse else None
        _check_value(attributes[source], kind, inverse, location)
        if inverse and kind.startswith('translate'):
            pivots[forward] = index
        operations.append(XformOp(index, name, source, kind, suffix, forward))
        seen[name] = index

    groups = []
    active = []
    for op in operations:
        if op.index in pivots:
            groups.append((op.index, pivots[op.index]))
            active.append(op.index)
        elif op.inverse_of in pivots:
            if active.pop() != op.inverse_of:
                raise ValueError(f'xformOpOrder[{op.index}] {op.name!r}: crossing pivot groups')
    return XformStack(tuple(operations), reset_index, tuple(groups))
