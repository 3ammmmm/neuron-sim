"""The store of the path traced frames made inside the step loop.

``Options(pathtrace=PathTrace(every=N))`` with ``N >= 1`` switches on the render term ``pathtrace_frames``. After
every step the term asks :meth:`Frames.due`; on every N-th step it path traces every camera of every environment
with the attached settings and keeps the result with :meth:`Frames.store`. ``sim.query('pathtrace',
latest=True)`` and ``Camera.render(mode='pathtrace')`` read it back with :meth:`Frames.select`.

Frame ``k`` (counted from 0) draws its random numbers from the sample counters ``k * spp`` to
``(k + 1) * spp - 1``, so consecutive frames never repeat their noise. With temporal denoising
(``Denoise(temporal=True)``) the store also keeps the ``'history'`` of the last frame and hands it to the next.

What runs where: everything here is host bookkeeping on every device. The render itself runs where
``sim.query('pathtrace')`` runs (see ``neuron_sim.render.wiring.pathtrace``).
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_scene.static import PathTrace

_STEP = 'step'


class Frames:
    """Counter and store of the frames that ``PathTrace.every`` makes inside the step loop.

    settings  the attached ``PathTrace`` (``Options.pathtrace``), or None (no frames are made).

    Attributes:

    settings  the settings every frame is rendered with (None without ``Options.pathtrace``).
    every     ``settings.every``: a frame after every ``every``-th step; 0 makes no frames.
    count     the steps seen so far (advanced by :meth:`due`).
    frame     the frames made so far; the next frame starts at the sample counter ``frame * spp``.
    latest    None before the first frame, else a dict of the outputs of the last frame (every environment, the
              arrays of ``settings.outputs``) and ``'step'``, the value of ``count`` when it was made.
    history   the ``'history'`` the last frame returned (temporal denoising only), else None.
    outdated  True after :meth:`stale` until the next :meth:`store`: the state changed without a step (restore,
              set_state, fork), so the latest frame no longer shows it and :meth:`current` is False.

    Raises TypeError when ``settings`` is neither None nor a ``PathTrace``.
    """

    def __init__(self, settings=None):
        if settings is not None and not isinstance(settings, PathTrace):
            raise TypeError(f'pathtrace frames: settings must be None or a PathTrace, not {type(settings).__name__}')
        self.settings = settings
        self.every = 0 if settings is None else int(settings.every)
        self.count = 0
        self.frame = 0
        self.latest = None
        self.history = None
        self.outdated = False

    @property
    def temporal(self):
        """True when the settings denoise with temporal accumulation, so each frame needs the last history."""
        denoise = None if self.settings is None else self.settings.denoise
        return denoise is not None and bool(denoise.temporal)

    @property
    def first_sample(self):
        """The first random sample counter of the next frame: ``frame * spp`` modulo 2**32."""
        spp = 1 if self.settings is None else int(self.settings.spp)
        return (self.frame * spp) % 2**32

    def due(self):
        """Count one step; return True when a frame is due after it (every ``every``-th step, never with 0)."""
        self.count += 1
        return self.every >= 1 and self.count % self.every == 0

    def current(self):
        """True when the latest frame was made after the latest step counted by :meth:`due`."""
        return (self.latest is not None and self.latest[_STEP] == self.count
                and not getattr(self, 'outdated', False))

    def stale(self, rows=None):
        """Mark the latest frame as not showing the state of ``rows`` any more (None: every environment).

        Called when the state changes without a step: ``sim.restore``, ``sim.set_state`` and ``sim.fork``.
        :meth:`current` turns False until the next :meth:`store`, so ``Camera.render(mode='pathtrace')`` renders
        anew; ``sim.query('pathtrace', latest=True)`` still returns the old frame. With temporal denoising the
        history count of ``rows`` is set to 0, so their next frame starts a new accumulation instead of blending
        in the images of the old state. The history arrays are replaced, never written in place.
        """
        self.outdated = True
        if self.history is None:
            return
        count = np.array(self.history['count'])
        count[slice(None) if rows is None else np.asarray(rows, dtype=np.int64)] = 0
        self.history = {**self.history, 'count': count}

    def clone_rows(self, src, dst):
        """Copy the latest frame and the history of rows ``src`` onto rows ``dst`` (``Sim.clone``).

        ``src`` and ``dst`` are equal-length index arrays. Every array of :attr:`latest` and :attr:`history` has
        the environment axis first; the arrays are replaced by copies, never written in place. The destination
        rows then hold the source rows' frame, which shows their copied state, and their next frame continues
        the source rows' temporal accumulation instead of the destination's old one.
        """
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        if not src.size:
            return

        def moved(table):
            if table is None:
                return None
            copied = {}
            for name, value in table.items():
                if isinstance(value, np.ndarray) and value.ndim >= 1:
                    value = np.array(value)
                    value[dst] = value[src]
                copied[name] = value
            return copied

        self.latest = moved(self.latest)
        self.history = moved(self.history)

    def store(self, result, step):
        """Keep the outputs of a new frame made after step ``step``; return the stored frame.

        result  the dict a render returned: output arrays of every environment, plus ``'history'`` with temporal
                denoising (kept in :attr:`history`, not in :attr:`latest`).
        step    the step count the frame belongs to (normally :attr:`count`).

        Advances :attr:`frame`. Raises TypeError when ``result`` is not a mapping of outputs.
        """
        if not hasattr(result, 'items'):
            raise TypeError(f'pathtrace frames: result must be the dict a render returned, not '
                            f'{type(result).__name__}')
        if isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer)) or step < 0:
            raise ValueError(f'pathtrace frames: step must be an integer >= 0, got {step!r}')
        latest = {name: value for name, value in result.items() if name != 'history'}
        latest[_STEP] = int(step)
        self.latest = latest
        self.history = result.get('history') if self.temporal else None
        self.outdated = False
        self.frame += 1
        return latest

    def select(self, env_ids=None):
        """The latest frame for the environments ``env_ids`` (indices into the batch; None: every one).

        Returns a new dict with every output of the frame, each array a copy holding the selected environments
        in the given order, and ``'step'``. Raises ValueError when no frame has been made yet.
        """
        if self.latest is None:
            if self.every < 1:
                raise ValueError('pathtrace: no frame was made inside the step loop; attach '
                                 'Options(pathtrace=PathTrace(every=N)) with N >= 1 and step')
            raise ValueError(f'pathtrace: no frame was made yet; the first one is made after step {self.every}')
        rows = slice(None) if env_ids is None else np.asarray(env_ids, dtype=np.int64)
        selected = {name: np.array(value[rows]) for name, value in self.latest.items() if name != _STEP}
        selected[_STEP] = self.latest[_STEP]
        return selected
