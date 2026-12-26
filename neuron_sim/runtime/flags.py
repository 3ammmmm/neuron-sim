"""Host-side names and diagnostics for per-environment flags.

Extensions follow the explicit module order in layout.EXTENSION_MODULES.
FLAG_BITS maps names to bit numbers (not masks); COUNTERS lists column names.
Each extension uses one reserved range: smooth 1..7, collision 8..15,
constraint/solver 16..23, sensor/render 24..30. Modules named layout_<range>
or layout_<range>_* are checked against that range as well. Other module names
declare their range through their bits. Counter order is module order followed
by list order; allocate Model.noverflow to at least the number of named counters.
Absent metadata is empty; an unnamed reserved counter column is not decoded.

BAD_STATE means NaN, infinity, or abs(value) > MuJoCo mjMAXVAL in qpos/qvel/qacc.
This module only reads diagnostics; check_state and other segments set them.
"""

from numbers import Integral

import numpy as np

from neuron_sim import ops, runtime

_RANGES = ((1, 7), (8, 15), (16, 23), (24, 30))
_OWNERS = dict(zip(("smooth", "collision", "constraint", "solver", "sensor", "render"),
                   (_RANGES[0], _RANGES[1], _RANGES[2], _RANGES[2], _RANGES[3], _RANGES[3]), strict=True))


def _name(name):
    if not isinstance(name, str) or not name:
        raise ValueError("flag and counter names must be nonempty strings")


def _registry():
    from neuron_sim.runtime.layout import EXTENSION_MODULES

    bits = {"BAD_STATE": 0}
    counts = {}
    used = {0}
    for module_name in EXTENSION_MODULES:
        module = ops.own_module(f"{runtime.__name__}.{module_name}")
        owner = module_name.removeprefix("layout_").split("_")[0]
        assigned = _OWNERS.get(owner)
        for name, position in getattr(module, "FLAG_BITS", {}).items():
            _name(name)
            if name in bits:
                raise ValueError(f"duplicate flag name: {name}")
            if isinstance(position, (bool, np.bool_)) or not isinstance(position, Integral):
                raise ValueError(f"flag bit must be an integer: {name}")
            if not 1 <= position <= 30:
                raise ValueError(f"flag bit out of range: {name}={position}")
            interval = next(span for span in _RANGES if span[0] <= position <= span[1])
            if assigned is None:
                assigned = interval
            if interval != assigned:
                raise ValueError(f"flag bit outside module range: {module_name}.{name}={position}")
            if position in used:
                raise ValueError(f"duplicate flag bit: {position}")
            bits[name] = int(position)
            used.add(position)
        counter_names = getattr(module, "COUNTERS", ())
        if not isinstance(counter_names, (list, tuple)):
            raise ValueError(f"{module_name}.COUNTERS must be a list or tuple of names")
        for name in counter_names:
            _name(name)
            if name in counts:
                raise ValueError(f"duplicate counter name: {name}")
            counts[name] = len(counts)
    return bits, counts


def bit(name):
    """Return the bit number for name; unknown names raise KeyError."""
    return _registry()[0][name]


def counter_index(name):
    """Return the overflow_count column for name; unknown names raise KeyError."""
    return _registry()[1][name]


def counter_count():
    """Return the number of named overflow columns across discovered extensions."""
    return len(_registry()[1])


def _integers(value, ndim, name):
    array = np.asarray(value)
    if array.ndim != ndim or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a {ndim}-dimensional integer array")
    return array


def decode(flags):
    """Return one (nenv,) boolean array per registered flag."""
    array = _integers(flags, 1, "flags")
    return {name: (array & (1 << position)) != 0 for name, position in _registry()[0].items()}


def counters(overflow_count):
    """Return named (nenv,) integer column views, preserving the input dtype."""
    array = _integers(overflow_count, 2, "overflow_count")
    columns = _registry()[1]
    if array.shape[1] < len(columns):
        raise ValueError("overflow_count has fewer columns than registered counters")
    return {name: array[:, column] for name, column in columns.items()}


def _arrays(d):
    flags = _integers(d.flags, 1, "flags")
    counts = _integers(d.overflow_count, 2, "overflow_count")
    if flags.shape[0] != counts.shape[0] or flags.shape[0] != d.nenv:
        raise ValueError("diagnostic arrays must match nenv")
    return flags, counts


def any_bad(d):
    """Whether any flag or overflow counter is nonzero, including unnamed slots."""
    flags, counts = _arrays(d)
    return bool(np.any(flags) or np.any(counts))


def summary(d):
    """Summarize affected environments and cumulative counts without clearing them."""
    flags, counts = _arrays(d)
    decoded = decode(flags)
    named_counts = counters(counts)
    status = "BAD" if np.any(flags) or np.any(counts) else "OK"
    parts = [f"{status}: {d.nenv} environments", f"flagged: {np.count_nonzero(flags)} environments"]
    parts.extend(f"{name}: {np.count_nonzero(values)} environments" for name, values in decoded.items())
    parts.extend(f"{name}: {sum(map(int, values))} total" for name, values in named_counts.items())
    unnamed = counts[:, len(named_counts):]
    if np.any(unnamed):
        parts.append(f"unnamed counters: {sum(map(int, unnamed.flat))} total")
    return "; ".join(parts)
