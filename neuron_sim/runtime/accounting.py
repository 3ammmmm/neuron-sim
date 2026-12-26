"""Launch accounting only; simulator measurements are not hardware timings."""

import math
from collections.abc import Mapping
from copy import deepcopy
from numbers import Integral, Real

from neuron_sim.runtime.device_names import canonical


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return int(value)


def _allocated(value):
    return None if value is None else _count(value, 'sbuf_allocated')


def launch_allocations(launches, snapshot):
    """Validate the whole physical launch stream before recording even transfers."""
    indices = [index for index, launch in enumerate(launches) if launch.get('executed') == 'chip']
    if len(indices) != len(snapshot):
        raise ValueError('allocation count does not match chip launches')
    values = [None] * len(launches)
    for index, item in zip(indices, snapshot, strict=True):
        launch = launches[index]
        if (not isinstance(item, Mapping) or 'sbuf_allocated' not in item
                or not isinstance(launch.get('kernel'), str) or not launch['kernel']
                or not isinstance(item.get('kernel'), str) or item['kernel'] != launch['kernel']
                or _count(item.get('nenv'), 'nenv') != _count(launch.get('nenv'), 'nenv')):
            raise ValueError(f'allocation does not match launch {index}')
        values[index] = _allocated(item['sbuf_allocated'])
    return values


def _allocation():
    return {'calls': 0, 'sbuf_allocated': None}


def _add_allocation(total, calls, sbuf_allocated):
    total['calls'] += calls
    if sbuf_allocated is not None:
        total['sbuf_allocated'] = max(total['sbuf_allocated'] or 0, sbuf_allocated)


def _empty():
    return {
        "calls": 0,
        "seconds": 0.0,
        "instructions": {},
        "instruction_calls": 0,
        "sbuf_peak": None,
        "bytes_in": 0,
        "bytes_out": 0,
    }


def _merge(total, entry):
    for name in ("calls", "seconds", "instruction_calls", "bytes_in", "bytes_out"):
        total[name] += entry[name]
    for engine, count in entry["instructions"].items():
        total["instructions"][engine] = total["instructions"].get(engine, 0) + count
    if entry["sbuf_peak"] is not None:
        total["sbuf_peak"] = max(total["sbuf_peak"] or 0, entry["sbuf_peak"])


class Recorder:
    """Accumulate launches until reset; no synchronization or timing is performed.

    ``instructions`` maps engine names to counts; None means unknown, whereas
    an empty mapping means a known zero. ``sbuf_peak`` is the logical byte peak.
    ``sbuf_allocated`` is the compiler allocation per partition; missing values
    count as calls but do not contribute to the maximum in allocation_report().
    Devices are ``sim`` (simulator), ``trn`` (hardware), ``reference`` (the NumPy reference on the host)
    and ``host``; the public names (``cpu``, ``simulator``, ``trainium``) are accepted too.

    Reports group launches by segment, with a separate breakdown by device.
    Segment totals count calls, not distinct names. Instruction totals sum only
    supplied counts; ``instruction_calls`` exposes their coverage. Fractions are
    in [0, 1], or None for an empty denominator. The instruction fraction is also
    None if any launch lacks counts. Only hardware intervals report chip time.
    """

    def __init__(self):
        self.reset()

    def record(self, segment, device, seconds, *, instructions=None, sbuf_peak=None, bytes_in=0, bytes_out=0,
               nenv=None, kernel=None, sbuf_allocated=None, core=None):
        """Record one launch; bytes_in/out mean host-to-device/device-to-host."""
        if not isinstance(segment, str) or not segment:
            raise ValueError("segment must be a nonempty string")
        device = canonical(device)
        if device not in ("sim", "trn", "reference", "host"):
            raise ValueError("device must be cpu, simulator, trainium or host (also accepted: reference, sim, trn)")
        if isinstance(seconds, bool) or not isinstance(seconds, Real):
            raise TypeError("seconds must be a real number")
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be finite and nonnegative")
        counts = {}
        if instructions is not None:
            if not isinstance(instructions, Mapping):
                raise TypeError("instructions must map engine names to counts")
            for engine, count in instructions.items():
                if not isinstance(engine, str) or not engine:
                    raise ValueError("engine names must be nonempty strings")
                counts[str(engine)] = _count(count, "instructions")
        entry = {
            "calls": 1,
            "seconds": seconds,
            "instructions": counts,
            "instruction_calls": int(instructions is not None),
            "sbuf_peak": None if sbuf_peak is None else _count(sbuf_peak, "sbuf_peak"),
            "bytes_in": _count(bytes_in, "bytes_in"),
            "bytes_out": _count(bytes_out, "bytes_out"),
        }
        allocated = _allocated(sbuf_allocated)
        if nenv is not None:
            launch = dict(segment=segment, kernel=kernel, nenv=_count(nenv, 'nenv'),
                          executed='chip' if device == 'trn' else 'host', seconds=seconds)
            if core is not None and device == 'trn':
                stats = self._cores.setdefault(_count(core, 'core'), {'launches': 0, 'seconds': 0.0})
                stats['launches'] += 1
                stats['seconds'] += seconds
            self._launches.append(launch)
        devices = self._segments.setdefault(str(segment), {})
        _merge(devices.setdefault(str(device), _empty()), entry)
        allocations = self._allocations.setdefault(str(segment), {})
        _add_allocation(allocations.setdefault(str(device), _allocation()), 1, allocated)

    def allocation_report(self) -> dict:
        """Count all calls and report maximum measured bytes per SBUF partition."""
        segments = deepcopy(self._allocations)
        devices = {}
        totals = _allocation()
        for segment, entries in segments.items():
            subtotal = _allocation()
            for device, entry in entries.items():
                _add_allocation(subtotal, **entry)
                _add_allocation(devices.setdefault(device, _allocation()), **entry)
            _add_allocation(totals, **subtotal)
            segments[segment] = {**subtotal, 'devices': entries}
        return dict(segments=segments, devices=devices, totals=totals)

    def transfer(self, direction, size, copies=1):
        self._copies[direction] += copies
        self._bytes[direction] += size

    def report(self) -> dict:
        """Return an independent, JSON-serializable snapshot of accumulated calls."""
        segments = {}
        devices = {}
        total = _empty()
        for segment, entries in self._segments.items():
            subtotal = _empty()
            breakdown = {}
            for device, entry in entries.items():
                snapshot = _empty()
                _merge(snapshot, entry)
                breakdown[device] = snapshot
                _merge(subtotal, entry)
                _merge(devices.setdefault(device, _empty()), entry)
            _merge(total, subtotal)
            segments[segment] = {**subtotal, "devices": breakdown}
        device_segments = sum(devices.get(device, {}).get("calls", 0) for device in ("sim", "trn"))
        device_instructions = sum(
            sum(devices.get(device, {}).get("instructions", {}).values()) for device in ("sim", "trn")
        )
        instruction_total = sum(total["instructions"].values())
        for direction, size in self._bytes.items():
            total[f'bytes_{direction}'] += size
        hardware = 'trn' in devices or 'host' in devices
        chip_seconds = devices.get('trn', {}).get('seconds', 0.0)
        return {
            **({'cores': deepcopy(self._cores)} if self._cores else {}),
            **({'launches': deepcopy(self._launches)} if self._launches else {}),
            'host_copies': sum(self._copies.values()),
            'copies': self._copies.copy(),
            "segments": segments,
            "devices": devices,
            "totals": total,
            "total_segments": total["calls"],
            "device_segments": device_segments,
            "host_segments": total["calls"] - device_segments,
            "chip_fraction": {
                "segments": device_segments / total["calls"] if total["calls"] else None,
                "instructions": (
                    device_instructions / instruction_total
                    if instruction_total and total["instruction_calls"] == total["calls"]
                    else None
                ),
                "seconds": chip_seconds / total['seconds'] if hardware and total['seconds'] else None,
            },
        }

    def reset(self):
        """Clear all launches, starting a new reporting interval (for example a step)."""
        self._segments = {}
        self._allocations = {}
        self._launches = []
        self._cores = {}
        self._copies = {'in': 0, 'out': 0}
        self._bytes = {'in': 0, 'out': 0}
