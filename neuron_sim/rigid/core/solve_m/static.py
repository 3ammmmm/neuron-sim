# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: cached sparse level and scatter indices.
"""Cached sparse substitution indices, shared by the NumPy reference and kernel builds."""

import numpy as np

from neuron_sim.rigid.core.factor_m.static import factor_levels
from neuron_sim.runtime.tree import dof_levels
from neuron_sim.types import Binding

BINDING = Binding(segment="solve_m", reads=("qLD", "qLDiagInv", "qfrc_smooth"), writes=("qacc_smooth",))


def solve_levels(m):
    """Return (transpose, lower) passes of (target, address, source) tables.

    Transpose targets run deepest first; lower targets run shallowest first.
    Targets can repeat within a level and must be scatter-added. All indices
    are read-only int32 arrays, independent of environment and RHS counts.
    """
    def build():
        depth = np.empty(m.nv, dtype=np.int32)
        for level, rows in enumerate(dof_levels(m)):
            depth[rows] = level
        transpose, lower = {}, {}
        for row in range(m.nv):
            start = int(m.M_rowadr[row])
            for address in range(start, start + int(m.M_rownnz[row]) - 1):
                ancestor = int(m.M_colind[address])
                transpose.setdefault(int(depth[ancestor]), []).append((ancestor, address, row))
                lower.setdefault(int(depth[row]), []).append((row, address, ancestor))

        def freeze(groups, reverse):
            result = []
            for level in sorted(groups, reverse=reverse):
                arrays = tuple(np.asarray(indices, dtype=np.int32) for indices in zip(*groups[level], strict=True))
                for array in arrays:
                    array.flags.writeable = False
                result.append(arrays)
            return tuple(result)

        return freeze(transpose, True), freeze(lower, False)

    return m.cache(("solve_m", "levels"), build)


def _lanes(target):
    counts, lanes = {}, []
    for index, dest in enumerate(target):
        lane = counts.get(dest, 0)
        if lane == len(lanes):
            lanes.append([])
        lanes[lane].append(index)
        counts[dest] = lane + 1
    for indices in lanes:
        lane = np.array(indices, dtype=np.int32)
        lane.flags.writeable = False
        yield lane


def solve_lanes(m):
    """Partition each level into scatter operations with distinct destinations."""
    def build():
        def partition(levels):
            for entries in levels:
                for lane in _lanes(entries[0]):
                    arrays = tuple(entry[lane] for entry in entries)
                    for array in arrays:
                        array.flags.writeable = False
                    yield arrays
        return tuple(tuple(partition(levels)) for levels in solve_levels(m))
    return m.cache(("solve_m", "lanes"), build)


def factor_lanes(m):
    """Per-level disjoint scatter lanes, local pivot owners and column diagonals."""
    def build():
        levels = []
        diagonal = m.M_rowadr + m.M_rownnz - 1
        for diag, lower, lower_diag, *_, target in factor_levels(m):
            owner = np.searchsorted(diag, lower_diag).astype(np.int32)
            other = diagonal[m.M_colind[lower]]
            for array in (owner, other):
                array.flags.writeable = False
            levels.append((tuple(_lanes(target)), owner, other))
        return tuple(levels)
    return m.cache(("factor_m", "lanes"), build)


def factor_components(m):
    """Map packed entries to independent DoF trees for matrix error reductions."""
    def build():
        root = np.empty(m.nv, dtype=np.int32)
        for row, parent in enumerate(m.dof_parentid):
            root[row] = row if parent < 0 else root[parent]
        roots, component = np.unique(root, return_inverse=True)
        packed = np.repeat(component, m.M_rownnz).astype(np.int32)
        packed.flags.writeable = False
        return packed, len(roots)
    return m.cache(("factor_m", "components"), build)
