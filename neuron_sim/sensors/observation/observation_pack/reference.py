"""Route named observation components between batch fields and dense frames."""

from typing import NamedTuple

import numpy as np


class Route(NamedTuple):
    field: str
    component: int
    column: int
    env: int | None = None


def _index(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("expected an integer address")
    if value < 0:
        raise IndexError("negative address")
    return int(value)


def _batch(fields):
    if not fields:
        raise ValueError("at least one field is needed to define the batch")
    first = next(iter(fields.values()))
    if first.ndim < 1 or first.dtype not in (np.float32, np.float64):
        raise ValueError("expected batched float32 or float64 fields")
    for name, array in fields.items():
        if not isinstance(name, str) or not name or array.shape[:1] != first.shape[:1] or array.dtype != first.dtype:
            raise ValueError("named fields must share batch size and precision")
    return len(first), first.dtype


def _routes(fields, routes, shape, valid=None):
    nenv, width = shape
    occupied = np.zeros(shape, bool)
    for route in routes:
        name, component, column, env = Route(*route)
        if not isinstance(name, str) or not name:
            raise ValueError("expected a field name")
        component, column = _index(component), _index(column)
        rows = slice(None)
        if env is not None:
            env = _index(env)
            if env >= nenv:
                raise IndexError("environment outside batch")
            rows = slice(env, env + 1)
        if column >= width:
            raise IndexError("column outside frame")
        if occupied[rows, column].any():
            raise ValueError("overlapping output columns")
        occupied[rows, column] = True
        address = None
        if name in fields:
            dims = fields[name].shape[1:]
            if component >= int(np.prod(dims, dtype=np.intp)):
                raise IndexError(f"component outside {name}")
            address = (rows, *np.unravel_index(component, dims))
        yield name, address, (rows, column)
    if valid is not None and (valid & ~occupied).any():
        raise ValueError("valid slot without a route")


def observation_pack(fields, routes, width, *, available=None, fill_value=0):
    """Return (values, valid) of shape (nenv, width) without modifying fields.

    Fields map names to same-precision float arrays (nenv, ...). Each Route
    selects a C-order component and a unique output column for all rows or
    just one env. Repeated reads are legal. Optional boolean availability
    arrays match their fields. Holes, absent names and unavailable components
    retain fill_value and a false bit, independently of the numeric value.
    """
    nenv, dtype = _batch(fields)
    available = {} if available is None else available
    for name, mask in available.items():
        if name not in fields or mask.shape != fields[name].shape or mask.dtype != np.bool_:
            raise ValueError("availability must match a field and be boolean")
    if np.ndim(fill_value) != 0:
        raise ValueError("expected a scalar fill value")
    values = np.full((nenv, _index(width)), fill_value, dtype=dtype)
    valid = np.zeros(values.shape, bool)
    for name, source, output in _routes(fields, routes, values.shape):
        if source is not None:
            valid[output] = available[name][source] if name in available else True
            np.copyto(values[output], fields[name][source], where=valid[output])
    return values, valid


def observation_unpack(fields, routes, values, valid):
    """Restore valid components into independent copies of the target fields.

    Use the same routes as for packing. Invalid slots never write. Reject
    valid slots without a target and multiple valid writes to one component
    in one environment, even for equal values. No input is ever mutated.
    """
    nenv, dtype = _batch(fields)
    if values.ndim != 2 or len(values) != nenv or values.dtype != dtype:
        raise ValueError("frame must match batch size and precision")
    if valid.shape != values.shape or valid.dtype != np.bool_:
        raise ValueError("expected one boolean bit per frame element")
    result = {name: array.copy() for name, array in fields.items()}
    written = {}
    for name, target, output in _routes(fields, routes, values.shape, valid):
        active = valid[output]
        if not active.any():
            continue
        if target is None:
            raise ValueError(f"missing target: {name}")
        if name not in written:
            written[name] = np.zeros(fields[name].shape, bool)
        if (written[name][target] & active).any():
            raise ValueError(f"overlapping writes to {name}")
        written[name][target] |= active
        np.copyto(result[name][target], values[output], where=active)
    return result
