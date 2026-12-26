"""Lossless integration snapshots for same-model Sim batches on device cpu.

Version 1: one canonical JSON line, the listed arrays in C order, then the
32-byte SHA-256 digest of the array bytes.
Only STATE_FIELDS are persisted. The normal forward plan rebuilds pose,
velocity, contacts, constraint forces, acceleration and sensors at saved time;
step diagnostics, work buffers and model caches are not integration state.
The header's model digest covers the static model; a configuration object in
it counts by a stable description of its value, not by where it sits in memory
(see _digest_stream), so a file restores into a Sim built anew in another process.

A Sim with attached topics (Options that keep per-row state, such as the
randomize record or cloth state, or a render chain with inputs) is refused on
save and on restore: the archive cannot hold that state, and a restore would
lose it. Use ``sim.save`` / ``sim.restore`` for such a Sim.
"""

import json
from collections.abc import Mapping
from copy import copy
from dataclasses import fields as dataclass_fields, is_dataclass
from enum import Enum
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import BuiltinFunctionType, CodeType, FunctionType, MethodType, ModuleType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import loader, plan
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.runtime.accounting import Recorder

OPERATOR = Operator(
    name="state_archive",
    summary="Lossless integration snapshots for same-model Sim batches on device cpu.",
    reference=("STATE_FIELDS", "save_state", "restore_state"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

STATE_FIELDS = (
    "time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
    "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat",
)


class _Unstable(ValueError):
    """A static configuration value with no description that is the same in every process."""


def _stable(key, value):
    """None when ``value`` has stable array bytes, else 32 bytes that describe it.

    Numbers, text and numeric arrays keep their own bytes, so the digest of a
    model without configuration objects is unchanged. A value with a
    ``fingerprint()`` method is its fingerprint. Any other value (an object, a
    function, a tuple of them) is the SHA-256 digest of a canonical
    description: equal configurations give equal bytes in every process.
    """
    if callable(getattr(value, 'fingerprint', None)) and not isinstance(value, type):
        return np.frombuffer(value.fingerprint(), np.uint8)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, RecursionError):
        array = None
    if array is not None and not array.dtype.hasobject:
        return None
    digest = sha256()
    try:
        _describe(value, digest.update, set())
    except _Unstable as error:
        raise ValueError(f'the static configuration {key!r} cannot be saved: {error}') from None
    return np.frombuffer(digest.digest(), np.uint8)


def _name(item):
    return f'{getattr(item, "__module__", None)}.{getattr(item, "__qualname__", getattr(item, "__name__", None))}'


def _record(write, *head, raw=b''):
    """One self-delimiting record: a JSON line that ends with the length of the raw bytes after it."""
    write(json.dumps([*head, len(raw)]).encode() + b'\n')
    write(raw)


def _encoded(value, active):
    parts = []
    _describe(value, parts.append, active)
    return b''.join(parts)


def _code(code, write, active):
    _record(write, 'code', list(code.co_names), raw=code.co_code)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            _code(constant, write, active)
        else:
            _describe(constant, write, active)


def _describe(value, write, active):
    """Write a canonical description of ``value``; raise _Unstable for a value that has none.

    Covered: None, numbers, text, numpy scalars and arrays, enums, classes,
    functions (by qualified name; a nested function or lambda also by its
    code, defaults and closure), partials, bound methods, mappings, sets,
    sequences, dataclasses, objects with a ``fingerprint()`` and other objects
    by their attributes.
    """
    kind = type(value)
    if isinstance(value, Enum):
        return _record(write, 'enum', _name(kind), value.name)
    if value is None or kind in (bool, int, str):
        return _record(write, kind.__name__, value)
    if kind is float:
        return _record(write, 'float', value.hex())
    if kind is complex:
        return _record(write, 'complex', value.real.hex(), value.imag.hex())
    if kind in (bytes, bytearray):
        return _record(write, kind.__name__, raw=bytes(value))
    if isinstance(value, np.generic) and not value.dtype.hasobject:
        return _record(write, 'scalar', value.dtype.str, raw=value.tobytes())
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return _record(write, 'array', value.dtype.str, value.shape, raw=np.ascontiguousarray(value).tobytes())
    if isinstance(value, type):
        return _record(write, 'type', _name(value))
    if isinstance(value, ModuleType):
        return _record(write, 'module', value.__name__)
    if isinstance(value, np.ufunc) or (isinstance(value, BuiltinFunctionType)
                                       and isinstance(value.__self__, (ModuleType, type(None)))):
        return _record(write, 'builtin', _name(value))
    if callable(getattr(value, 'fingerprint', None)):
        return _record(write, 'fingerprint', _name(kind), raw=bytes(value.fingerprint()))
    if id(value) in active:
        raise _Unstable(f'{_name(kind)} refers to itself')
    active.add(id(value))
    try:
        _compound(value, kind, write, active)
    finally:
        active.discard(id(value))


def _compound(value, kind, write, active):
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            raise _Unstable('a structured array with objects')
        _record(write, 'objects', value.shape)
        for item in value.ravel():
            _describe(item, write, active)
    elif isinstance(value, partial):
        _record(write, 'partial', len(value.args))
        for item in (value.func, *value.args, value.keywords):
            _describe(item, write, active)
    elif isinstance(value, (MethodType, BuiltinFunctionType)):
        # A method bound to an object: the same function on another object is another method.
        _record(write, 'method', getattr(value, '__name__', None))
        if isinstance(value, MethodType):
            _describe(value.__func__, write, active)
        else:
            _record(write, 'builtin', _name(type(value.__self__)))
        _describe(value.__self__, write, active)
    elif isinstance(value, FunctionType):
        _record(write, 'function', _name(value))
        if '<' in value.__qualname__:
            # A nested function or a lambda: its name does not pick one function out.
            _code(value.__code__, write, active)
            cells = value.__closure__ or ()
            try:
                captured = tuple(cell.cell_contents for cell in cells)
            except ValueError:
                raise _Unstable(f'{_name(value)} has an empty closure cell') from None
            for item in (value.__defaults__, value.__kwdefaults__, captured):
                _describe(item, write, active)
    elif isinstance(value, Mapping):
        items = sorted(((_encoded(key, active), item) for key, item in value.items()), key=lambda pair: pair[0])
        _record(write, 'mapping', _name(kind), len(items))
        for key, item in items:
            write(key)
            _describe(item, write, active)
    elif isinstance(value, (set, frozenset)):
        items = sorted(_encoded(item, active) for item in value)
        _record(write, 'set', _name(kind), len(items))
        for item in items:
            write(item)
    elif isinstance(value, (tuple, list)):
        _record(write, 'sequence', _name(kind), len(value))
        for item in value:
            _describe(item, write, active)
    elif is_dataclass(value):
        names = [entry.name for entry in dataclass_fields(value) if entry.compare]
        _record(write, 'dataclass', _name(kind), names)
        for name in names:
            _describe(getattr(value, name), write, active)
    else:
        attributes = dict(getattr(value, '__dict__', {}))
        for cls in kind.__mro__:
            slots = getattr(cls, '__slots__', ())
            for slot in (slots,) if isinstance(slots, str) else slots:
                if slot not in ('__dict__', '__weakref__') and hasattr(value, slot):
                    attributes[slot] = getattr(value, slot)
        if not attributes and not hasattr(value, '__dict__'):
            raise _Unstable(f'{_name(kind)} has no stable description')
        _record(write, 'object', _name(kind), sorted(attributes))
        for name in sorted(attributes):
            _describe(attributes[name], write, active)


def _digest_stream(model, write):
    """Write the canonical byte stream of the static model, the one _model_digest hashes.

    The groups are the sizes, the arrays, the static values (``stat``) and the
    options, each in name order. Every entry is a JSON line of its name, dtype
    and shape, then its array bytes. A static value with no stable bytes of its
    own (a configuration object, a function) stands as the 32 bytes that
    ``_stable`` describes it by, so equal configurations give equal streams in
    every process; numbers, text and numeric arrays keep their own bytes. A
    static value with no stable description raises ValueError.
    """
    for group, described in ((model.sizes, False), (model.arrays, False), (model.stat, True),
                             (vars(model.opt), False)):
        for name, value in sorted(group.items()):
            if described:
                stable = _stable(name, value)
                if stable is not None:
                    value = stable
            array = np.asarray(value)
            write(json.dumps([name, array.dtype.str, array.shape]).encode())
            write(array.tobytes())


def _model_digest(model):
    """The SHA-256 hex digest of the static model stream (see _digest_stream)."""
    digest = sha256()
    _digest_stream(model, digest.update)
    return digest.hexdigest()


def _topic_fields(model):
    """The batch fields that attached topics keep per row: step extension state and render chain inputs."""
    return tuple(spec.name for item in plan.declarations(model)
                 for spec in (item.inputs if isinstance(item, RenderChain) else item.state))


def _header(sim):
    if sim._device != "reference":
        raise ValueError("state archives require a Sim on device cpu")
    if _topic_fields(sim._model):
        raise ValueError("state archives hold the integration state only; "
                         "use sim.save / sim.restore for a Sim with attached topics")
    if sim._model.nhistory or sim._model.nuserdata:
        raise ValueError("history and userdata are outside the archived state layout")
    fields = []
    for name in STATE_FIELDS:
        array = getattr(sim._data, name)
        fields.append({"name": name, "dtype": array.dtype.str, "shape": array.shape})
    header = {"version": 1, "model": _model_digest(sim._model), "nenv": sim._data.nenv, "fields": fields}
    return json.dumps(header).encode() + b"\n"


def save_state(sim, path):
    """Write the entire batch, preserving environment order and floating-point bits.

    Raises ValueError for a Sim with attached topics (see the module docstring).
    """
    header = _header(sim)
    state = sim.read(*STATE_FIELDS)
    digest = sha256()
    with Path(path).open("wb") as stream:
        stream.write(header)
        for name in STATE_FIELDS:
            raw = state[name].tobytes()
            digest.update(raw)
            stream.write(raw)
        stream.write(digest.digest())


def restore_state(sim, path):
    """Validate against the target layout, then commit only after forward succeeds.

    Raises ValueError for a Sim with attached topics (see the module docstring).
    """
    template = _header(sim)
    size = sum(getattr(sim._data, name).nbytes for name in STATE_FIELDS)
    with Path(path).open("rb") as stream:
        if stream.read(len(template)) != template:
            raise ValueError("incompatible state archive header")
        payload = stream.read(size)
        digest = sha256(payload)
        if len(payload) != size or stream.read(digest.digest_size + 1) != digest.digest():
            raise ValueError("corrupt state archive payload")

    staged = copy(sim)
    staged._recorder = Recorder()
    state = {}
    offset = 0
    for name in STATE_FIELDS:
        array = getattr(sim._data, name)
        values = np.frombuffer(payload, array.dtype, array.size, offset)
        state[name] = values.reshape(array.shape).copy()
        offset += array.nbytes
    # The constraint row keys are not in the archive and no step writes them: they take their reset value.
    blank = sim._with_row_keys(loader.make_data(sim._model, sim._data.nenv, sim._data.dtype),
                               np.arange(sim._data.nenv))
    staged._data = blank.replace(**state)
    staged.forward()
    sim._data = staged._data
    sim._recorder = staged._recorder
