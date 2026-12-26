"""Conservative material remap on an ordered open cable."""

from typing import NamedTuple

import numpy as np


class Inflow(NamedTuple):
    density: np.ndarray
    velocity: np.ndarray
    marker: np.ndarray
    scalar: np.ndarray


class Flux(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray
    marker_mass: np.ndarray
    scalar_mass: np.ndarray


class CableMaterialTransport(NamedTuple):
    mass: np.ndarray
    momentum: np.ndarray
    marker: np.ndarray
    scalar: np.ndarray
    node_mass: np.ndarray
    velocity: np.ndarray
    incoming: Flux
    outgoing: Flux


def run(length, mass, momentum, marker, scalar, payout, inflow: Inflow, new_length=None) -> CableMaterialTransport:
    """Move piecewise uniform material along segments joining nodes i and i+1.

    mass (nenv, nseg) sets precision. Reference length, mass-specific scalar,
    momentum (..., 3) and marker fractions (..., nlabel) are segment fields.
    Use one-hot fractions for pure labels. Inflow fields use two slots instead
    of nseg, start then end. Fluxes are frame totals, not rates.

    Positive payout (nenv,) feeds the start and moves material toward the end.
    New boundaries in old material coordinates start at -payout and advance by
    new_length (default length). Thus the end can also feed or drain material.
    Zero-length slots carry no material. Feed the first four outputs back as
    segment state; node velocity is a mass-lumped readout, not segment state.
    """
    if mass.ndim != 2 or mass.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 mass of shape (nenv, nseg)')
    nenv, nseg = mass.shape
    nlabel = np.shape(marker)[-1]

    def field(value, *shape):
        array = np.broadcast_to(np.asarray(value, dtype=mass.dtype), (nenv, *shape))
        if not np.isfinite(array).all():
            raise ValueError('expected finite material data')
        return array

    length = field(length, nseg)
    new_length = length if new_length is None else field(new_length, nseg)
    density = field(inflow.density, 2)
    if (np.any(length < 0) or np.any(new_length < 0) or np.any(density < 0)
            or np.any(mass < 0) or not np.isfinite(mass).all()):
        raise ValueError('expected finite nonnegative lengths, masses and densities')

    origin = np.zeros((nenv, 1), dtype=mass.dtype)
    old = np.concatenate((origin, length.cumsum(axis=1)), axis=1)
    new = np.concatenate((origin, new_length.cumsum(axis=1)), axis=1) - field(payout)[:, None]
    left = np.minimum(new[:, :1], origin)
    right = np.maximum(new[:, -1:], old[:, -1:])
    source = np.concatenate((left, old, right), axis=1)
    target = np.concatenate((left, new, right), axis=1)
    width = np.diff(source)
    overlap = np.maximum(0, np.minimum(target[:, 1:, None], source[:, None, 1:])
                         - np.maximum(target[:, :-1, None], source[:, None, :-1]))
    fraction = np.divide(overlap, width[:, None], out=np.zeros_like(overlap), where=width[:, None] > 0)

    feed = density * width[:, [0, -1]]

    def combine(start_end, segments):
        return np.concatenate((start_end[:, :1], segments, start_end[:, 1:]), axis=1)

    source_mass = combine(feed, mass)
    source_momentum = combine(feed[..., None] * field(inflow.velocity, 2, 3), field(momentum, nseg, 3))
    labels = combine(field(inflow.marker, 2, nlabel), field(marker, nseg, nlabel))
    tracer = combine(field(inflow.scalar, 2), field(scalar, nseg))
    specific = np.concatenate((labels, tracer[..., None]), axis=2)
    totals = np.concatenate((source_mass[..., None], source_momentum, source_mass[..., None] * specific), axis=2)
    totals = np.where((source_mass > 0)[..., None], totals, 0)
    moved = fraction @ totals

    def ends(values):
        pair = values[:, [0, -1]]
        return Flux(pair[..., 0], pair[..., 1:4], pair[..., 4:-1], pair[..., -1])

    state = moved[:, 1:-1]
    segment_mass = state[..., 0]
    carried = np.divide(state[..., 4:], segment_mass[..., None], out=np.zeros_like(state[..., 4:]),
                        where=segment_mass[..., None] > 0)
    same = (old == new)
    unchanged = same[:, :-1] & same[:, 1:] & (segment_mass > 0)
    carried = np.where(unchanged[..., None], specific[:, 1:-1], carried)
    nodes = np.zeros((nenv, nseg + 1, 4), dtype=mass.dtype)
    nodes[:, :-1] = state[..., :4] / 2
    nodes[:, 1:] += state[..., :4] / 2
    velocity = np.divide(nodes[..., 1:], nodes[..., :1], out=np.zeros_like(nodes[..., 1:]), where=nodes[..., :1] > 0)
    return CableMaterialTransport(segment_mass, state[..., 1:4], carried[..., :-1], carried[..., -1],
                                  nodes[..., 0], velocity, ends(totals), ends(moved))
