"""Single-writer publication of coherent batched field snapshots."""

from typing import NamedTuple

import numpy as np


class Candidate(NamedTuple):
    value: np.ndarray
    frame: np.ndarray
    generation: np.ndarray
    complete: np.ndarray


class ViewSnapshotPublisher:
    """Templates define (nenv, width) fields; their contents are ignored.

    Generation starts at zero. Frame -1 denotes an empty snapshot. Each field
    stages its newest complete candidate independently of the two output slots.
    A committed frame is immutable, including its optional-field membership.
    """

    def __init__(self, templates, required):
        self.required = tuple(required)
        if not self.required or not set(self.required) <= templates.keys():
            raise ValueError("required must be a nonempty subset of template fields")
        first = templates[self.required[0]]
        if first.ndim != 2 or first.dtype not in (np.float32, np.float64):
            raise ValueError("expected float32 or float64 field matrices")
        nenv = len(first)
        self.generation = np.zeros(nenv, dtype=np.int64)
        self.frame = np.full(nenv, -1, dtype=np.int64)
        self.front = np.zeros(nenv, dtype=np.intp)
        self.buffers = {}
        self.valid = {}
        self._pending = {}
        self._frames = {}
        for name, field in templates.items():
            if field.ndim != 2 or len(field) != nenv or field.dtype != first.dtype:
                raise ValueError("fields must match batch and precision")
            self.buffers[name] = np.zeros((nenv, 2, field.shape[1]), dtype=field.dtype)
            self.valid[name] = np.zeros((nenv, 2), dtype=bool)
            self._pending[name] = np.zeros_like(field)
            self._frames[name] = self.frame.copy()

    def _reset(self, reset_ids):
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise ValueError("reset_ids must be an integer vector")
        if np.any(ids < 0) or np.any(ids >= len(self.front)):
            raise IndexError("reset_ids outside batch")
        ids = np.unique(ids.astype(np.intp))
        if np.any(self.generation[ids] == np.iinfo(np.int64).max):
            raise OverflowError("generation exhausted")
        self.generation[ids] += 1
        self.front[ids] = 0
        self.frame[ids] = -1
        for name in self.buffers:
            self.buffers[name][ids] = 0
            self.valid[name][ids] = False
            self._frames[name][ids] = -1
            self._pending[name][ids] = 0

    def publish(self, candidates, *, reset_ids=()):
        """Reset selected rows first, then ingest a mapping of names to Candidates.

        Return a per-row commit mask. Missing, incomplete, wrong-generation and
        non-advancing updates are ignored. Only matching optional fields appear;
        the others read as zero with a false validity bit.
        """
        for name, (value, frame, generation, complete) in candidates.items():
            target = self._pending[name]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"{name}: candidate does not match template")
            for tag in (frame, generation):
                if tag.shape != self.frame.shape or tag.dtype.kind != 'i':
                    raise ValueError("frame and generation must be signed integer vectors")
            if complete.shape != self.frame.shape or complete.dtype != bool:
                raise ValueError("complete must be a boolean vector")
        if len(reset_ids):
            self._reset(reset_ids)
        for name, (value, frame, generation, complete) in candidates.items():
            accept = complete & (generation == self.generation) & (frame > self.frame) & (frame > self._frames[name])
            self._pending[name][accept] = value[accept]
            self._frames[name][accept] = frame[accept]

        next_frame = self._frames[self.required[0]]
        publish = next_frame > self.frame
        for name in self.required[1:]:
            publish &= self._frames[name] == next_frame
        rows = np.flatnonzero(publish)
        back = 1 - self.front[rows]
        for name, buffer in self.buffers.items():
            matches = self._frames[name][rows] == next_frame[rows]
            self.valid[name][rows, back] = matches
            buffer[rows, back] = np.where(matches[:, None], self._pending[name][rows], 0)
        self.frame[rows] = next_frame[rows]
        self.front[rows] = back
        return publish

    def read(self):
        """Return independent dictionaries of visible values and validity bits."""
        selection = np.arange(len(self.front)), self.front
        return (
            {name: data[selection] for name, data in self.buffers.items()},
            {name: bits[selection] for name, bits in self.valid.items()},
        )
