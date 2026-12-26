"""Timing protocol and JSON output shared by the two benchmark scripts.

The protocol for one measurement:

1. one call, then a sync; its time is reported as the first call (it includes compiling and loading);
2. calls for ``warmup_s`` seconds of wall clock, then a sync;
3. calls until ``record_s`` seconds of wall clock have passed (at least one), then a sync.

Only window 3 counts toward the rate. A sync at each edge makes sure no queued work leaks across an edge.
This module imports neither the engine nor MuJoCo.
"""

import argparse
import json
import math
import os
import platform
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

__all__ = ["DEFAULT_NENV", "PACKAGES", "argument_type", "environment", "failure", "integer_type", "jsonable",
           "number_type", "parse_counts", "rates", "timed_window", "write_report"]

# Distributions whose versions go into every report; a missing one is recorded as None.
PACKAGES = ("neuron_sim", "mujoco", "numpy", "nki", "neuronx-cc", "nrtpy")
# Environment counts both scripts measure unless told otherwise.
DEFAULT_NENV = "1,8,64,128,512,1024,2048,4096,8192"


def _seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number of seconds, zero or more")
    return float(value)


def timed_window(step, warmup_s, record_s, sync, clock=time.perf_counter):
    """Time ``step`` with the protocol of this module and return the counts and durations.

    ``step()`` performs one call, ``sync()`` waits until every call issued so far has finished and
    ``clock()`` returns seconds (``time.perf_counter`` by default). Returns a dict with ``first_call_s``
    (the first call and its sync), ``warmup_calls``, ``warmup_s`` (measured), ``calls`` and ``seconds`` (the
    recorded window, sync included).
    """
    warmup_s = _seconds(warmup_s, "warmup_s")
    record_s = _seconds(record_s, "record_s")
    start = clock()
    step()
    sync()
    first = clock() - start

    warmup_calls = 0
    start = clock()
    while clock() - start < warmup_s:
        step()
        warmup_calls += 1
    sync()
    warmed = clock() - start

    calls = 0
    start = clock()
    while True:
        step()
        calls += 1
        if clock() - start >= record_s:
            break
    sync()
    seconds = clock() - start
    return dict(first_call_s=first, warmup_calls=warmup_calls, warmup_s=warmed, calls=calls, seconds=seconds)


def rates(calls, steps_per_call, nenv, seconds, dt, price_per_hour=None):
    """Return the throughput of a recorded window.

    - ``env_steps``: environments times steps done in the window;
    - ``env_steps_per_s``: ``env_steps / seconds``;
    - ``realtime_factor``: simulated seconds per wall-clock second over all environments
      (``env_steps_per_s * dt``);
    - ``env_steps_per_dollar``: ``env_steps_per_s * 3600 / price_per_hour`` when a price is given, else None.

    Rates are None when ``seconds`` is not positive.
    """
    for value, name in ((calls, "calls"), (steps_per_call, "steps_per_call"), (nenv, "nenv")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if price_per_hour is not None and not (math.isfinite(price_per_hour) and price_per_hour > 0):
        raise ValueError("price_per_hour must be a positive number")
    env_steps = int(calls) * int(steps_per_call) * int(nenv)
    per_s = env_steps / seconds if seconds > 0 else None
    return dict(
        env_steps=env_steps,
        env_steps_per_s=per_s,
        realtime_factor=None if per_s is None else per_s * float(dt),
        env_steps_per_dollar=None if per_s is None or price_per_hour is None else per_s * 3600.0 / price_per_hour,
    )


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        pass
    if name == "neuron_sim":
        # Run from a source tree without installing: the package states its own version.
        try:
            import neuron_sim

            return getattr(neuron_sim, "__version__", None)
        except ImportError:
            return None
    return None


def environment():
    """Describe the host and the software versions, for the report."""
    try:
        usable = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        usable = None
    try:
        load = list(os.getloadavg())
    except (AttributeError, OSError):
        load = None
    return {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.node(),
        "cpu_count": os.cpu_count(),
        "usable_cpus": usable,
        "load_average": load,
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in PACKAGES},
    }


def jsonable(value):
    """Return ``value`` as plain JSON types: NumPy values become Python ones, NaN and infinities None."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_report(path, report):
    """Write ``report`` as indented JSON to ``path``, creating parent folders. NaN and infinities become null.

    The text goes to a temporary file beside ``path`` that then replaces it, so a run stopped during the write
    leaves the previous complete report, never a truncated one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(report), indent=2, allow_nan=False)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text + "\n", encoding="utf-8")
    os.replace(partial, path)
    return path


def parse_counts(text):
    """Parse a comma list of positive integers: ``"1,128,1024"`` gives ``[1, 128, 1024]``.

    Raises ValueError for an empty list, a non-integer or a value below 1.
    """
    items = [item.strip() for item in str(text).split(",")]
    if not items or any(not item for item in items):
        raise ValueError(f"expected a comma list of positive integers, got {text!r}")
    counts = []
    for item in items:
        if not item.isdigit() or int(item) < 1:
            raise ValueError(f"expected a positive integer, got {item!r}")
        counts.append(int(item))
    return counts


def failure(error):
    """The text an error row records: ``"<type>: <message>"``."""
    return f"{type(error).__name__}: {error}"


def argument_type(parse):
    """Wrap a parser that raises ValueError so that argparse prints its message."""
    def convert(text):
        try:
            return parse(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None

    convert.__name__ = parse.__name__
    return convert


def integer_type(minimum):
    """An argparse type for an integer of at least ``minimum``."""
    def integer(text):
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"expected an integer, got {text!r}") from None
        if value < minimum:
            raise ValueError(f"expected an integer of at least {minimum}, got {value}")
        return value

    return argument_type(integer)


def number_type(positive):
    """An argparse type for a finite number that is positive, or zero or more when ``positive`` is False."""
    def number(text):
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"expected a number, got {text!r}") from None
        if not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"expected a {'positive' if positive else 'nonnegative'} number, got {text!r}")
        return value

    return argument_type(number)
