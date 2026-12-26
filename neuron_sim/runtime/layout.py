"""Shared Data schema and host-side tile geometry."""

from collections.abc import Callable
from dataclasses import dataclass, fields, replace as _replace
from functools import cache, partial
from math import prod
from operator import index

import numpy as np

from neuron_sim import ops, runtime
from neuron_sim.runtime import flags
from neuron_sim.types import make_data_class


@dataclass(frozen=True)
class FieldSpec:
    """One field of the batch.

    ``tile`` says how one environment's value sits on the device when the model's kernels use more than one
    SBUF partition per environment (:func:`partitions`); with one partition per environment every value is
    laid out as ``"env"``. The values are listed in :data:`TILES`. ``tile_fill`` is the value of the padding
    elements of a ``"wide"`` field (None: copies of the environment's first element).
    """

    name: str
    shape: tuple
    kind: str
    stage: str
    put: str | Callable
    get: Callable | None = None
    zero: int = 0
    tile: str = "env"
    tile_tail: tuple | None = None
    tile_fill: float | None = None

    def __post_init__(self):
        _tile(self.tile)
        if self.tile != "env" and self.tile_tail is not None:
            raise ValueError(f'{self.name}: a {self.tile!r} field cannot have a tile_tail; its tile tail is its shape')
        if self.tile_fill is not None:
            if self.tile != "wide":
                raise ValueError(f'{self.name}: tile_fill pads a "wide" field, the field is {self.tile!r}')
            _fill(self.tile_fill)

    @property
    def tile_dtype(self):
        return np.float32 if self.kind == "real" else None


def _matrix(name, mjm, mjd, model):
    value = getattr(mjd, name)
    return value.reshape(value.shape[0], 3, 3)


def _rows(source, prefix, count):
    lengths = getattr(source, prefix + "_rownnz")
    starts = getattr(source, prefix + "_rowadr")
    columns = getattr(source, prefix + "_colind")
    for row in range(count):
        span = slice(starts[row], starts[row] + lengths[row])
        yield row, span, columns[span]


def _jacobian(name, mjm, mjd, model):
    tendon = name == "ten_J"
    count = model.ntendon if tendon else model.nout
    values = getattr(mjd, name)
    dense = np.zeros((count, model.nv), dtype=values.dtype)
    for row, span, columns in _rows(mjm if tendon else mjd, "ten_J" if tendon else "moment", count):
        dense[row, columns] = values[span]
    return dense


def _full_mass(model, values):
    dense = np.zeros((*values.shape[:-1], model.nv, model.nv), dtype=values.dtype)
    for row, span, columns in _rows(model, "M", model.nv):
        dense[..., row, columns] = dense[..., columns, row] = values[..., span]
    return dense


def _counter_count(model):
    if hasattr(model, "noverflow"):
        return model.noverflow
    return max(1, flags.counter_count())


def _empty_counts(mjm, mjd, model):
    return np.zeros(_counter_count(model), dtype=np.int32)


def _group(stage, shape, names, *, reader=None, get=None, kind="real"):
    return tuple(FieldSpec(name, shape, kind, stage, partial(reader, name) if reader else name, get)
                 for name in names.split())


FIELDS = (
    *_group("state", ("nq",), "qpos"),
    *_group("state", ("nv",), "qvel qfrc_applied qacc_warmstart"),
    *_group("state", ("na",), "act"), *_group("state", (), "time"),
    *_group("state", ("nu",), "ctrl"), *_group("state", ("nbody", 6), "xfrc_applied"),
    *_group("state", ("nmocap", 3), "mocap_pos"), *_group("state", ("nmocap", 4), "mocap_quat"),
    *_group("state", ("neq",), "eq_active", kind="bool"),
    *_group("pos", ("nbody", 3), "xpos xipos subtree_com"), *_group("pos", ("nbody", 4), "xquat"),
    *_group("pos", ("nbody", 3, 3), "xmat ximat", reader=_matrix), *_group("pos", ("njnt", 3), "xanchor xaxis"),
    *_group("pos", ("ngeom", 3), "geom_xpos"), *_group("pos", ("ngeom", 3, 3), "geom_xmat", reader=_matrix),
    *_group("pos", ("nsite", 3), "site_xpos"), *_group("pos", ("nsite", 3, 3), "site_xmat", reader=_matrix),
    *_group("pos", ("ncam", 3), "cam_xpos"), *_group("pos", ("ncam", 3, 3), "cam_xmat", reader=_matrix),
    *_group("pos", ("nlight", 3), "light_xpos light_xdir"),
    *_group("pos", ("nbody", 10), "cinert crb"), *_group("pos", ("nv", 6), "cdof"),
    *_group("pos", ("nC",), "M", get=_full_mass), *_group("pos", ("nC",), "qLD"),
    *_group("pos", ("nv",), "qLDiagInv"), *_group("pos", ("ntendon",), "ten_length"),
    *_group("pos", ("ntendon", "nv"), "ten_J", reader=_jacobian),
    *_group("pos", ("nout",), "actuator_length"), *_group("pos", ("nout", "nv"), "actuator_moment", reader=_jacobian),
    *_group("vel", ("ntendon",), "ten_velocity"), *_group("vel", ("nout",), "actuator_velocity"),
    *_group("vel", ("nbody", 6), "cvel"), *_group("vel", ("nv", 6), "cdof_dot"),
    *_group("vel", ("nv",), "qfrc_bias qfrc_spring qfrc_damper qfrc_gravcomp qfrc_fluid qfrc_passive"),
    *_group("vel", ("nbody", 3), "subtree_linvel subtree_angmom"),
    *_group("acc", ("na",), "act_dot"), *_group("acc", ("nout",), "actuator_force"),
    *_group("acc", ("nv",), "qfrc_actuator qfrc_smooth qacc_smooth qacc qfrc_constraint qfrc_inverse"),
    *_group("acc", ("nbody", 6), "cacc cfrc_int cfrc_ext"), *_group("sensor", ("nsensordata",), "sensordata"),
    FieldSpec("flags", (), "int", "flags", lambda mjm, mjd, model: np.int32(0)),
    FieldSpec("overflow_count", ("noverflow",), "int", "flags", _empty_counts),
)


# Add every new layout extension here in module name order.
EXTENSION_MODULES = ("layout_constraint", "layout_contact", "layout_render", "layout_tendon_path")


def extensions():
    return tuple(ops.own_module(f"{runtime.__name__}.{name}") for name in EXTENSION_MODULES)


def table(m):
    specs = list(FIELDS)
    for module in extensions():
        specs.extend(module.FIELDS)
    result = {}
    for spec in specs:
        if spec.name in result:
            raise ValueError(f"duplicate layout field: {spec.name}")
        result[spec.name] = spec
    return result


_class_for = cache(make_data_class)


def data_class():
    return _class_for(tuple(table(None)))


def _width(G):
    if isinstance(G, (bool, np.bool_)) or index(G) < 1:
        raise ValueError("G must be a positive integer")
    return int(G)


# Partitions per environment (P). P = 1 is the default layout: one environment per SBUF partition, G of them
# packed in each. With P > 1 one environment spans P consecutive partitions, so a launch covers 128 / P
# environments and the batch loop runs ceil(nenv * P / 128) times. G and P never both exceed 1.

PARTITIONS = "partitions_per_env"
"""``Model.stat`` key of the partitions per environment a builder chose for the model's wide kernels."""

TILES = ("env", "wide", "replicated", "compact")
"""How one environment's field sits on the device with P > 1.

- ``"env"``: one partition per environment, as with P = 1. The field keeps P = 1 whatever the model's P.
- ``"wide"``: the leading axis (particles, nodes, elements) is split over the environment's P partitions.
  Element ``i`` sits in partition ``i % P`` of the environment, row ``i // P``; the last row is padded.
- ``"replicated"``: the environment's whole value is copied into each of its P partitions.
- ``"compact"``: one HBM row per environment, ``128 / P`` rows per stored batch; a kernel broadcasts the row
  over the environment's partitions when it loads it. In SBUF it is laid out like ``"replicated"``.

Padding of a wide field: the elements past ``n`` in the last row hold the field's fill (``FieldSpec.tile_fill``,
or copies of the environment's first element when it is None) only as uploaded, host-written or initialised.
Once a kernel writes the field, its padding holds whatever that kernel computed there. A kernel must therefore
never rely on the padding of a field a kernel writes: it clears it with :func:`wide_valid` or a validity field.
Fields no kernel writes (index tables, validity masks) keep their fill, so an index field of the matrix-engine
exchange pads with ``exchange_ops.static.NONE`` and a validity field with 0. A kernel that reads a wide
port declares the same fill as the stored field (``conv.Kernel.port_fills``); launches refuse a mismatch.
"""


def _partitions(P):
    if isinstance(P, (bool, np.bool_)) or index(P) < 1 or 128 % index(P):
        raise ValueError("P must be a positive integer that divides 128")
    return int(P)


def _tile(tile):
    if tile not in TILES:
        raise ValueError(f"unknown tile layout {tile!r}; expected one of {TILES}")
    return tile


def _fill(fill):
    """``fill`` as a float; NaN is refused, since a NaN fill never compares equal to itself."""
    if isinstance(fill, (bool, np.bool_)):
        raise ValueError("tile fill must be a number")
    fill = float(fill)
    if fill != fill:
        raise ValueError("tile fill cannot be NaN")
    return fill


def partitions(model):
    """The partitions per environment of ``model``'s wide kernels: ``model.stat[PARTITIONS]``, else 1."""
    return _partitions(getattr(model, "stat", {}).get(PARTITIONS, 1))


def with_partitions(model, P):
    """A copy of ``model`` whose wide kernels and fields use ``P`` partitions per environment.

    ``P = 1`` returns ``model`` itself when it already has P = 1, so caches built on it stay shared.
    """
    P = _partitions(P)
    if P == partitions(model):
        return model
    stat = {key: value for key, value in model.stat.items() if key != PARTITIONS}
    if P > 1:
        stat[PARTITIONS] = P
    return _replace(model, stat=stat)


def choose_partitions(fits):
    """The smallest P (1, 2, 4, ..., 128) for which ``fits(P)`` is true, or None when none fits.

    A builder passes a test of its kernel's bytes per partition against ``conv.CAPACITY``.
    """
    return next((P for P in (1, 2, 4, 8, 16, 32, 64, 128) if fits(P)), None)


def envs_per_batch(G=1, P=1):
    """Environments one launch covers: ``128 * G`` with P = 1, ``128 // P`` with P > 1."""
    G, P = _width(G), _partitions(P)
    if G > 1 and P > 1:
        raise ValueError("G and P cannot both exceed 1")
    return 128 * G // P


def batch_count(nenv, G=1, P=1):
    """Launches that cover ``nenv`` environments: ``ceil(nenv * P / (128 * G))``."""
    if isinstance(nenv, (bool, np.bool_)) or index(nenv) < 0:
        raise ValueError("nenv must be a nonnegative integer")
    return -(-index(nenv) // envs_per_batch(G, P))


def wide_rows(count, P):
    """Rows per partition of a wide axis of ``count`` elements over ``P`` partitions."""
    if isinstance(count, (bool, np.bool_)) or index(count) < 0:
        raise ValueError("count must be a nonnegative integer")
    return -(-index(count) // _partitions(P))


def wide_valid(count, P, dtype=np.float32):
    """The ``(P, wide_rows(count, P))`` mask of one environment: 1 where a real element sits, 0 in the padding.

    The partition axis comes first, as in a tile; a kernel that pads with copies of the first element clears
    the padding with this mask, or with a validity field whose ``tile_fill`` is 0.
    """
    rows = wide_rows(count, P)
    return (np.arange(rows)[None, :] * P + np.arange(P)[:, None] < count).astype(dtype)


@dataclass(frozen=True)
class Placement:
    """How one environment's field sits in SBUF partitions and in the rows of one stored HBM batch.

    ``Placement()`` is the default layout (P = 1). Any ``tile`` with P = 1 is the default layout; ``"env"``
    with P > 1 is refused, since such a field keeps P = 1. ``fill`` pads a wide axis (None: copies of the
    first element; ignored for other tiles) and is part of the comparison, so a kernel port and the stored
    field it reads must agree on it (see :data:`TILES` for what the padding holds after a kernel writes it).
    """

    partitions: int = 1
    tile: str = "env"
    fill: float | None = None

    def __post_init__(self):
        P = _partitions(self.partitions)
        object.__setattr__(self, "partitions", P)
        tile = _tile(self.tile)
        if P == 1:
            object.__setattr__(self, "tile", "env")
            object.__setattr__(self, "fill", None)
        elif tile == "env":
            raise ValueError('an "env" field keeps one partition per environment')
        elif tile != "wide" or self.fill is None:
            object.__setattr__(self, "fill", None)
        else:
            object.__setattr__(self, "fill", _fill(self.fill))

    @property
    def wide(self):
        return self.tile == "wide"

    def envs(self, G=1):
        """Environments in one stored batch and one launch."""
        return envs_per_batch(G, self.partitions)

    def rows(self, G=1):
        """HBM rows of one stored batch: ``128 * G``, or ``128 / P`` for a compact field."""
        envs = envs_per_batch(G, self.partitions)
        return envs if self.tile == "compact" else 128 * _width(G)

    def row_tail(self, tail):
        """The tail of one HBM row and one SBUF partition for an environment's tail ``tail``."""
        tail = tuple(tail)
        if not self.wide:
            return tail
        if not tail:
            raise ValueError("a wide field needs a leading axis")
        return (wide_rows(tail[0], self.partitions), *tail[1:])

    def hbm_shape(self, tail, G=1):
        """Shape of one stored batch."""
        return (self.rows(G), *self.row_tail(tail))

    def spread(self, array):
        """Lay ``(envs, *tail)``, one batch of environments, out as the rows of :meth:`hbm_shape`."""
        array = np.asarray(array)
        P = self.partitions
        if P == 1 or self.tile == "compact":
            return array
        if self.tile == "replicated":
            return np.repeat(array, P, axis=0)
        envs, count, *rest = array.shape
        rows = wide_rows(count, P)
        extra = rows * P - count
        if extra:
            if self.fill is None:
                padding = np.repeat(array[:, :1], extra, axis=1)
            else:
                padding = np.full((envs, extra, *rest), self.fill, array.dtype)
            array = np.concatenate((array, padding), axis=1)
        return np.ascontiguousarray(array.reshape(envs, rows, P, *rest).swapaxes(1, 2).reshape(envs * P, rows, *rest))

    def join(self, physical, envs, tail):
        """Undo :meth:`spread`: the stored rows of ``envs`` environments (any shape of that size) as ``(envs, *tail)``.

        A replicated field is read from the first partition of each environment.
        """
        physical = np.asarray(physical)
        tail = tuple(tail)
        P = self.partitions
        if P == 1 or self.tile == "compact":
            return physical.reshape(envs, *tail)
        if self.tile == "replicated":
            return physical.reshape(envs, P, *tail)[:, 0]
        count, *rest = tail
        rows = wide_rows(count, P)
        grid = physical.reshape(envs, P, rows, *rest).swapaxes(1, 2)
        return grid.reshape(envs, rows * P, *rest)[:, :count]


DEFAULT_PLACEMENT = Placement()


def placement(spec, model):
    """The :class:`Placement` of field ``spec`` in ``model``: ``"env"`` fields and P = 1 give the default."""
    P = partitions(model)
    if P == 1 or spec.tile == "env":
        return DEFAULT_PLACEMENT
    return Placement(P, spec.tile, spec.tile_fill)


def field_shapes(spec, m):
    """Resolve the host and tile tails for one environment."""
    def size(dim):
        if callable(dim):
            value = dim(m)
        elif isinstance(dim, str):
            value = _counter_count(m) if dim == "noverflow" else getattr(m, dim)
        else:
            value = dim
        if isinstance(value, (bool, np.bool_)) or index(value) < 0:
            raise ValueError("field dimensions must be nonnegative integers")
        return index(value)

    host_shape = tuple(map(size, spec.shape))
    if spec.tile_tail is None:
        return host_shape, host_shape
    tile_tail = tuple(map(size, spec.tile_tail))
    if prod(host_shape) != prod(tile_tail):
        raise ValueError(f"{spec.name}: host shape {host_shape} and tile shape {tile_tail} differ in element count")
    return host_shape, tile_tail


def tile_shape(spec, m, G, P=1):
    """The SBUF tile of ``spec``: ``(128, G, *tail)``; with P > 1 a wide field holds ``ceil(n / P)`` rows.

    ``P`` applies to fields whose ``tile`` is not ``"env"``; an ``"env"`` field keeps ``(128, G, *tail)``.
    """
    if _partitions(P) == 1 or spec.tile == "env":
        return (128, _width(G), *field_shapes(spec, m)[1])
    envs_per_batch(G, P)
    return (128, 1, *Placement(P, spec.tile).row_tail(field_shapes(spec, m)[1]))


def bytes_per_partition(spec, m, G, P=1):
    return 4 * prod(tile_shape(spec, m, G, P)[1:])


def _constant(array):
    return not array.flags.writeable and array.strides[0] == 0


def _take(array, selection, count):
    if count and _constant(array):
        return np.broadcast_to(array[:1], (count, *array.shape[1:]))
    return array[selection]


def _select(d, selection, count):
    return d.replace(nenv=count, **{field.name: _take(getattr(d, field.name), selection, count) for field in fields(d)
                                    if field.name not in ("nenv", "dtype")})


_CONTACT_AND_CONSTRAINT = ("cand_", "contact_", "efc_")


@dataclass(frozen=True)
class _Rows:
    real: np.ndarray
    count: int


@cache
def _padded_class(base):
    class Padded(base):
        """Expand contact and constraint snapshots only when a caller requests an array."""

        def __post_init__(self):
            values = vars(self)
            pending = {name: rows for name, rows in values.items() if isinstance(rows, _Rows)}
            for name, rows in pending.items():
                values[name] = np.broadcast_to(rows.real[:1], (rows.count, *rows.real.shape[1:]))
            super().__post_init__()
            values["_pending"] = pending
            for name in pending:
                del values[name]

        def __getattr__(self, name):
            values = vars(self)
            pending = values.get("_pending", {})
            snapshot = pending.get(name)
            if snapshot is None:
                raise AttributeError(name)
            rows = snapshot.real
            array = np.empty((self.nenv, *rows.shape[1:]), dtype=rows.dtype)
            array[:len(rows)] = rows
            array[len(rows):] = rows[0]
            result = values.setdefault(name, array)
            pending.pop(name, None)
            return result

        def replace(self, **changes):
            return super().replace(**(self._pending | changes))

    return Padded


def pad(d, G, P=1):
    """Pad ``d`` to whole launches with copies of environment 0; also return the mask of real environments.

    A launch covers ``128 * G`` environments, or ``128 / P`` with ``P`` partitions per environment.
    """
    block = 128 * _width(G) if P == 1 else envs_per_batch(G, P)
    count = d.nenv + (-int(d.nenv)) % block
    indices = np.arange(count)
    valid = indices < d.nenv
    indices[~valid] = 0
    pending = getattr(d, "_pending", {})
    if count == d.nenv and not pending:
        return _select(d, indices, count), valid
    arrays = {}
    for field in fields(d):
        name = field.name
        if name in ("nenv", "dtype"):
            continue
        array = pending[name].real if name in pending else getattr(d, name)
        if name.startswith(_CONTACT_AND_CONSTRAINT) and not _constant(array):
            arrays[name] = _Rows(array.copy(), count)
        else:
            arrays[name] = _take(array, indices, count)
    if not any(isinstance(value, _Rows) for value in arrays.values()):
        return d.replace(nenv=count, **arrays), valid
    cls = type(d) if hasattr(d, "_pending") else _padded_class(type(d))
    return cls(nenv=count, dtype=d.dtype, **arrays), valid


def unpad(d, nenv):
    if not 0 <= index(nenv) <= d.nenv:
        raise ValueError("nenv outside padded batch")
    return _select(d, slice(nenv), nenv)
