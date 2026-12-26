"""Shared pieces of the cable thermal terms: node temperatures (``cable_node_temperature``) advanced on the
live chains of the committed snapshot."""

import numpy as np


def timestep(sim):
    """The model timestep, the ``dt`` of the cable advance."""
    return float(sim._model.opt.timestep)


def advance(sim, temperature, call, nodes=(), segments=()):
    """Run ``call(group, snapshot, temperature)`` on every live chain with an edge of the committed snapshot,
    with the chain's rows of ``temperature``; returns the new temperature grid (other slots keep theirs) with
    the named node and segment outputs on the cable grid (a segment on its lower slot), and the snapshot."""
    solver = sim.solver('cable')
    snapshot = solver.committed()
    out = {'temperature': np.array(temperature, copy=True)}
    grid = out['temperature'].shape
    for group in solver.chains(snapshot):
        if not len(group.edges):
            continue
        result = call(group, snapshot, group.nodes(temperature))._asdict()
        group.place(out['temperature'], result['temperature'])
        for name in (*nodes, *segments):
            value = np.asarray(result[name])
            group.place(out.setdefault(name, np.zeros(grid + value.shape[2:], value.dtype)), value,
                        segment=name in segments)
    return out, snapshot
