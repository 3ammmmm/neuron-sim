"""The lane layout of the resident path tracer: which pixel of which environment sits in which kernel lane.

Every device runs this NumPy code on the host. A batch of rays ``(nenv, count)`` is cut into tiles of ``LANES``
rays; a tile belongs to one environment. Tiles are numbered environment by environment, and launch ``b`` holds
the ``G`` consecutive tiles ``b * G .. b * G + G - 1``. Group ``g`` of launch ``b`` is tile ``b * G + g``, and its
lane ``l`` holds pixel ``(tile % per_env) * LANES + l`` of environment ``tile // per_env``. This is the order of
``runtime.layout_render.ray_tiles`` followed by ``itertools.batched(tiles, G)``, the order the primitive hit,
mesh bound and light kernels already use, so their kernels read a resident buffer as it is.

A physical buffer has shape ``(batches, LANES, G, rows, cols)``: one ``(LANES, G, rows, cols)`` kernel tile per
launch. Lanes past the last pixel of an environment, and groups past the last tile, are padding. Padding lanes
hold the ``fill`` value, are marked invalid by ``Lanes.valid`` and carry ``-1`` in ``Lanes.env_of`` and
``Lanes.pixel_of``.
"""

import operator
from dataclasses import dataclass

import numpy as np

LANES = 128


def _count(value, name, smallest):
    """``value`` as a Python int of at least ``smallest`` (bools are refused)."""
    if isinstance(value, bool):
        raise TypeError(f'Lanes: {name} must be an integer, got a bool')
    try:
        value = operator.index(value)
    except TypeError:
        raise TypeError(f'Lanes: {name} must be an integer, got {type(value).__name__}') from None
    if value < smallest:
        raise ValueError(f'Lanes: {name} must be at least {smallest}, got {value}')
    return value


@dataclass(frozen=True)
class Lanes:
    """The lane layout of ``count`` rays in each of ``nenv`` environments, ``G`` tiles of ``LANES`` per launch.

    Parameters
    ----------
    nenv : int
        Number of environments (0 or more).
    count : int
        Rays (pixels) per environment (0 or more).
    G : int
        Tiles of ``LANES`` lanes per launch (1 or more), the ``G`` a kernel was built for.

    All methods are NumPy and run on the host for every device. They neither read nor change the instance.
    """

    nenv: int
    count: int
    G: int = 1

    def __post_init__(self):
        object.__setattr__(self, 'nenv', _count(self.nenv, 'nenv', 0))
        object.__setattr__(self, 'count', _count(self.count, 'count', 0))
        object.__setattr__(self, 'G', _count(self.G, 'G', 1))

    @property
    def per_env(self):
        """Tiles per environment: ``ceil(count / LANES)``."""
        return -(-self.count // LANES)

    @property
    def tiles(self):
        """Tiles of all environments: ``nenv * per_env``."""
        return self.nenv * self.per_env

    @property
    def batches(self):
        """Launches that hold every tile: ``ceil(tiles / G)``."""
        return -(-self.tiles // self.G)

    def _tile_env(self):
        """Environment of every tile slot ``b * G + g`` of every launch, ``-1`` for padding groups."""
        env = np.full(self.batches * self.G, -1, np.int64)
        if self.per_env:
            env[:self.tiles] = np.arange(self.tiles) // self.per_env
        return env

    def pack(self, values, fill=0., *, dtype=np.float32):
        """Lay per-ray values out in kernel lanes.

        Parameters
        ----------
        values : array_like
            ``(nenv, count)`` or ``(nenv, count, width)`` per-ray values.
        fill : float
            Value of the padding lanes and padding groups.
        dtype : numpy dtype, keyword only
            Dtype of the result, float32 by default. Kernels that take int32 words (random keys and counters)
            pass ``np.int32``; give such values as int32 bit patterns.

        Returns
        -------
        numpy.ndarray
            ``(batches, LANES, G, 1, width)`` (``width = 1`` for two-dimensional values): lane ``l`` of group ``g``
            of launch ``b`` holds the value of pixel ``(tile % per_env) * LANES + l`` of environment
            ``tile // per_env``, ``tile = b * G + g``.
        """
        values = np.asarray(values)
        if values.ndim not in (2, 3) or values.shape[:2] != (self.nenv, self.count):
            raise ValueError(f'Lanes.pack: values must have shape ({self.nenv}, {self.count}) or '
                             f'({self.nenv}, {self.count}, width), got {values.shape}')
        width = 1 if values.ndim == 2 else values.shape[2]
        values = values.reshape(self.nenv, self.count, width).astype(dtype, copy=False)
        lanes = np.full((self.nenv, self.per_env * LANES, width), fill, dtype)
        lanes[:, :self.count] = values
        slots = np.full((self.batches * self.G, LANES, width), fill, dtype)
        slots[:self.tiles] = lanes.reshape(self.tiles, LANES, width)
        physical = slots.reshape(self.batches, self.G, LANES, width).transpose(0, 2, 1, 3)
        return np.ascontiguousarray(physical[:, :, :, None, :])

    def unpack(self, physical, width=None):
        """Return per-ray values from kernel lanes; the inverse of :meth:`pack`.

        Parameters
        ----------
        physical : array_like
            ``(batches, LANES, G, ...)``: one kernel tile per launch, as :meth:`pack` makes it or as a kernel
            writes it (``(rows, cols)`` per lane, for example ``(1, 3)`` or ``(3, 1)``).
        width : int, optional
            Values per lane. ``None`` expects one value per lane and returns ``(nenv, count)``.

        Returns
        -------
        numpy.ndarray
            ``(nenv, count)`` or ``(nenv, count, width)`` in the dtype of ``physical``; padding is dropped.
        """
        physical = np.asarray(physical)
        expected = (self.batches, LANES, self.G)
        if physical.ndim < 3 or physical.shape[:3] != expected:
            raise ValueError(f'Lanes.unpack: physical must start with the axes {expected}, got {physical.shape}')
        size = int(np.prod(physical.shape[3:], dtype=np.int64))
        wanted = 1 if width is None else _count(width, 'width', 1)
        if size != wanted:
            raise ValueError(f'Lanes.unpack: physical holds {size} values per lane, expected {wanted}'
                             + ('; pass width' if width is None else ''))
        slots = physical.reshape(self.batches, LANES, self.G, size).transpose(0, 2, 1, 3)
        slots = slots.reshape(self.batches * self.G, LANES, size)[:self.tiles]
        rays = slots.reshape(self.nenv, self.per_env * LANES, size)[:, :self.count]
        rays = np.ascontiguousarray(rays)
        return rays.reshape(self.nenv, self.count) if width is None else rays

    def tables(self, values, lanes=1, *, dtype=np.float32):
        """Lay per-environment tables out per group: every group gets the table of its tile's environment.

        Parameters
        ----------
        values : array_like
            ``(nenv, rows, cols)``, one table per environment (poses, light rows, ...).
        lanes : int
            ``1`` for kernels that broadcast a table over the lanes of a group, ``LANES`` for kernels that read it
            per lane (every lane holds a copy).
        dtype : numpy dtype, keyword only
            Dtype of the result, float32 by default.

        Returns
        -------
        numpy.ndarray
            ``(batches, lanes, G, rows, cols)``; padding groups hold zeros.
        """
        values = np.asarray(values)
        if values.ndim != 3 or values.shape[0] != self.nenv:
            raise ValueError(f'Lanes.tables: values must have shape ({self.nenv}, rows, cols), got {values.shape}')
        if isinstance(lanes, bool) or lanes not in (1, LANES):
            raise ValueError(f'Lanes.tables: lanes must be 1 or {LANES}, got {lanes!r}')
        env = self._tile_env()
        groups = np.zeros((self.batches * self.G, *values.shape[1:]), dtype)
        groups[env >= 0] = values[env[env >= 0]]
        groups = groups.reshape(self.batches, 1, self.G, *values.shape[1:])
        return np.ascontiguousarray(np.broadcast_to(groups, (self.batches, lanes, *groups.shape[2:])))

    def env_of(self):
        """Environment of every group: ``(batches, G)`` int64, ``-1`` for padding groups."""
        return self._tile_env().reshape(self.batches, self.G)

    def pixel_of(self):
        """Pixel of every lane within its environment: ``(batches, LANES, G)`` int64, ``-1`` for padding."""
        pixel = np.full((self.batches * self.G, LANES), -1, np.int64)
        if self.per_env:
            local = np.arange(self.per_env * LANES).reshape(self.per_env, LANES)
            local = np.where(local < self.count, local, -1)
            pixel[:self.tiles] = np.tile(local, (self.nenv, 1))
        return np.ascontiguousarray(pixel.reshape(self.batches, self.G, LANES).transpose(0, 2, 1))

    def valid(self):
        """``(batches, LANES, G, 1, 1)`` float32: 1 on lanes that hold a pixel, 0 on padding."""
        return (self.pixel_of() >= 0).astype(np.float32)[..., None, None]
