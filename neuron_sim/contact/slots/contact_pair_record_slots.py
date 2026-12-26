"""Match up to two records of one geometry pair in an uncapped group."""

from itertools import permutations

import nki.language as nl

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_pair_record_slots",
    summary="Match one or two contact records of a geometry pair to the nearest active candidate positions.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def _distance(cx, candidate, record):
    delta = cx.binary('sub', candidate, record)
    cx.issue('mul', delta, delta, delta)
    square = cx.temp(1, 1)
    cx.issue('sum_cols', square, delta)
    cx.release(delta)
    zero = cx.binary('fill', square, 0)
    positive = cx.binary('greater', square, zero)
    cx.release(zero)
    safe = cx.select(positive, square, 1.)
    cx.release(positive)
    cx.issue('rsqrt_exact', safe, safe)
    cx.issue('mul', square, square, safe)
    cx.release(safe)
    return square


def emit(cx, candidate_pos, candidate_active, record_pos, record_active, group_start):
    """Borrow xyz and 0/1 tiles [C,3/1], [R,3/1]; return int32 position and valid [R,1].

    Candidate row j is group-relative position group_start+j, including inactive holes.
    Both input lists belong to the same pair. Absent records return (-1, 0).
    """
    count, records = candidate_pos.shape[0], record_pos.shape[0]
    if records not in (1, 2) or group_start < 0:
        raise ValueError('expected one or two record rows and nonnegative group offset')
    for xyz, mask, rows in ((candidate_pos, candidate_active, count), (record_pos, record_active, records)):
        if (xyz.shape != (rows, 3) or mask.shape != (rows, 1) or cx.dtypes[xyz.slot] != nl.float32
                or cx.dtypes[mask.slot] != nl.int32):
            raise ValueError('expected float32 xyz [rows,3] and int32 active [rows,1]')
    position = cx.temp(records, 1, nl.int32)
    valid = cx.temp(records, 1, nl.int32)
    cx.issue('fill', position, position, -1)
    edges = {}
    for row in range(records):
        for index in range(count):
            distance = _distance(cx, candidate_pos.rows(index, 1), record_pos.rows(row, 1))
            active = cx.binary('mul', candidate_active.rows(index, 1), record_active.rows(row, 1))
            edges[row, index] = cx.select(active, distance, float('inf'))
            cx.release(active)
            cx.release(distance)

    best = cx.temp(1, 1)
    value = cx.temp(1, 1, nl.int32)

    def consider(cost, assignment):
        take = cx.binary('greater', best, cost)
        cx.issue('copy_if', best, cost, take)
        for row, index in enumerate(assignment):
            cx.issue('fill', value, value, -1 if index is None else group_start + index)
            cx.issue('copy_if', position.rows(row, 1), value, take)
        cx.release(take)

    cx.issue('fill', best, best, float('inf'))
    for (row, index), cost in edges.items():
        consider(cost, tuple(index if other == row else None for other in range(records)))
    if records == 2:
        cx.issue('fill', best, best, float('inf'))
        for first, second in permutations(range(count), 2):
            cost = cx.binary('add', edges[0, first], edges[1, second])
            consider(cost, (first, second))
            cx.release(cost)
    for tile in (*edges.values(), best, value):
        cx.release(tile)
    cx.issue('ge', valid, position, 0)
    return position, valid
