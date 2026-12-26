"""Shared pieces of the cable slider terms: masses that ride the live chains of the committed snapshot, kept in
the added step fields ``cable_slider_*`` with one row per slider (``cable_slider_cable`` is the cable a slider
rides, -1 none). The terms run before the step, on the frozen committed chains, and add the slider loads to the
nodal loads of the coming step."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.wiring import _thermal

timestep = _thermal.timestep


class Riders(NamedTuple):
    """Live chains that carry sliders, with the same node and slider counts: environment and cable of each
    row, its node slots (in material order when asked), the sliders on it and the local edges ``(i, i + 1)``."""

    env: np.ndarray
    cable: np.ndarray
    slots: np.ndarray
    members: np.ndarray
    edges: np.ndarray

    def nodes(self, array):
        """Rows of a node field ``(env, cable, node, ...)`` as ``(row, node, ...)``."""
        return array[self.env[:, None], self.cable[:, None], self.slots]

    def sliders(self, array):
        """Rows of a slider field ``(env, slider, ...)`` as ``(row, slider, ...)``."""
        return array[self.env[:, None], self.members]

    def place(self, out, values):
        """Write ``(row, slider, ...)`` values into the slider grid ``out`` and return it."""
        out[self.env[:, None], self.members] = values
        return out

    def place_nodes(self, out, values):
        """Write ``(row, node, ...)`` values into the node grid ``out`` and return it."""
        out[self.env[:, None], self.cable[:, None], self.slots] = values
        return out

    def ends(self):
        """Slots of the first and last node of every row ``(row, 2)``."""
        return self.slots[:, [0, -1]]

    def end_segments(self):
        """Lower slots of the first and last segment of every row ``(row, 2)``, where segment fields live."""
        return np.stack((np.minimum(self.slots[:, 0], self.slots[:, 1]),
                         np.minimum(self.slots[:, -1], self.slots[:, -2])), axis=1)


def riders(solver, snapshot, cable, material=False):
    """The :class:`Riders` of the committed ``snapshot`` for the slider cables ``cable`` (env, slider): live
    chains with an edge and at least one slider, batched by node and slider count. With ``material`` the
    nodes of a reversed cable are taken in increasing material order."""
    owner = np.rint(np.asarray(cable)).astype(np.intp)
    batches = {}
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        for env, row, slots in zip(group.env, group.cable, group.slots, strict=True):
            members = np.flatnonzero(owner[env] == row)
            if not members.size:
                continue
            if material and snapshot['reverse'][env, row]:
                slots = slots[::-1]
            batches.setdefault((slots.size, members.size), []).append((env, row, slots, members))
    for (count, _), items in sorted(batches.items()):
        env, row, slots, members = zip(*items, strict=True)
        edges = np.stack((np.arange(count - 1), np.arange(1, count)), axis=1).astype(np.int32)
        yield Riders(np.array(env, np.intp), np.array(row, np.intp), np.stack(slots), np.stack(members), edges)


def controls(sim, snapshot):
    """Controls of the bound frame on the slots of the committed ``snapshot`` (zero where the frame does not
    hold a node)."""
    solver = sim.solver('cable')
    bound = sim._data.controls
    return solver.remap(bound, solver.bound_ids(), snapshot['node_id'], np.zeros_like(bound))


def per_slider(value, count, tail, dtype):
    """A constant shared by all environments as one row per slider ``(count, *tail)``."""
    return np.broadcast_to(np.asarray(value, dtype), (count, *tail))


def copies(*arrays):
    return tuple(np.array(array, copy=True) for array in arrays)


def spans(target, groups, dtype):
    """Initial ``cable_reel_length`` (env, cable): the material span (last minus first node ``arc``) of every
    live chain of ``target``; zero for a cable without nodes."""
    out = np.zeros(np.shape(target['arc'])[:2], dtype)
    for group in groups:
        marks = group.nodes(np.asarray(target['arc'], dtype))
        out[group.env, group.cable] = np.abs(marks[:, -1] - marks[:, 0])
    return out
