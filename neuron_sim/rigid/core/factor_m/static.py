# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Cached CSR elimination indices, shared by the NumPy reference and kernel builds."""

import numpy as np

from neuron_sim.runtime.tree import dof_levels
from neuron_sim.types import Binding

BINDING = Binding(segment="factor_m", reads=("M",), writes=("qLD", "qLDiagInv"))


def diagonal_addresses(m):
    """Read-only CSR diagonal addresses, cached independently of batch size."""
    def build():
        diagonal = np.asarray(m.M_rowadr + m.M_rownnz - 1, dtype=np.int32)
        diagonal.flags.writeable = False
        return diagonal

    return m.cache(("factor_m", "diagonal"), build)


def factor_levels(m):
    """Return deepest-first elimination tables with read-only int32 indices.

    Each tuple contains diagonal addresses, lower addresses, their diagonals,
    and update source, multiplier, pivot and destination addresses. Destinations
    can repeat across sibling rows and require scatter-add, not assignment.
    """
    def build():
        levels = []
        for level in reversed(dof_levels(m)):
            diag, lower, lower_diag = [], [], []
            source, multiplier, pivot, target = [], [], [], []
            for row in level:
                start = int(m.M_rowadr[row])
                end = start + int(m.M_rownnz[row]) - 1
                diag.append(end)
                lower.extend(range(start, end))
                lower_diag.extend([end] * (end - start))
                for address in range(start, end):
                    ancestor = m.M_colind[address]
                    width = int(m.M_rownnz[ancestor])
                    source.extend(range(start, start + width))
                    multiplier.extend([address] * width)
                    pivot.extend([end] * width)
                    target.extend(range(m.M_rowadr[ancestor], m.M_rowadr[ancestor] + width))
            arrays = tuple(np.asarray(indices, dtype=np.int32) for indices in (
                diag, lower, lower_diag, source, multiplier, pivot, target
            ))
            for array in arrays:
                array.flags.writeable = False
            levels.append(arrays)
        return tuple(levels)

    return m.cache(("factor_m", "levels"), build)
