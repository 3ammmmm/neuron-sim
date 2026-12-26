"""Work-balanced sub-batches for hard distance and area projections."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_colored_step.reference import _groups, _projection
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ColorPlan(NamedTuple):
    colors: np.ndarray
    load: np.ndarray
    offsets: np.ndarray
    source_slot: np.ndarray


class BalancedStep(NamedTuple):
    plan: ColorPlan
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    solved: np.ndarray
    executions: np.ndarray


def _plan(colors, active, workload, batch_count):
    if workload.shape not in (colors.shape, active.shape) or workload.dtype.kind not in 'iu' or np.any(workload < 0):
        raise ValueError('expected nonnegative integer work per constraint')
    work = np.broadcast_to(workload, active.shape)
    labels = np.unique(colors)
    load = np.zeros((len(active), len(labels), batch_count), dtype=np.int64)
    offsets = np.zeros((*load.shape[:2], batch_count + 1), dtype=np.intp)
    source = np.full(active.shape, -1, dtype=np.intp)
    for env, enabled in enumerate(active):
        cursor = 0
        for group, color in enumerate(labels):
            slots = np.flatnonzero(enabled & (colors == color))
            batches = [[] for _ in range(batch_count)]
            totals = load[env, group]
            for slot in sorted(slots, key=lambda index: -int(work[env, index])):
                batch = totals.argmin()
                total = int(totals[batch]) + int(work[env, slot])
                if total > np.iinfo(np.int64).max:
                    raise ValueError('batch load exceeds int64')
                totals[batch] = total
                batches[batch].append(slot)
            offsets[env, group, 0] = cursor
            for batch, members in enumerate(batches):
                source[env, cursor:cursor + len(members)] = members
                cursor += len(members)
                offsets[env, group, batch + 1] = cursor
    return ColorPlan(labels, load, offsets, source)


def _schedule(plan, families):
    for group in range(len(plan.colors)):
        for batch in range(plan.load.shape[2]):
            start, stop = plan.offsets[:, group, batch:batch + 2].T
            counts = stop - start
            env = np.repeat(np.arange(len(start)), counts)
            indices = np.arange(len(env)) + (stop - counts.cumsum())[env]
            slots = plan.source_slot[env, indices]
            for offset, topology, rest in families:
                selected = (slots >= offset) & (slots < offset + len(topology))
                if selected.any():
                    rows, original = env[selected], slots[selected]
                    local = original - offset
                    yield rows, original, topology[local], rest[rows, local]


def pbd_color_balance(timestep, position, velocity, acceleration, inv_mass, valid,
                      endpoints, rest_length, triangles, rest_area, colors,
                      constraint_valid, iterations, workload, batch_count) -> BalancedStep:
    """Use colored_step inputs plus integer work (C,) or (E,C) and B positive batches.

    Each environment schedules valid rows in descending work, ties by original
    slot (edges before faces). Pick the lightest batch, ties by lowest index.
    Zero work still runs. For each distinct ascending color and batch, load
    is (E,G,B); consecutive offsets (E,G,B+1) slice source_slot (E,C), padded
    with -1. Empty batches have equal offsets and zero load. Missing labels
    are omitted. Executions count visits, not successful solves, in input order.
    """
    for value, minimum in ((iterations, 0), (batch_count, 1)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
            raise ValueError('expected nonnegative integer iterations and positive integer batch count')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite valid inverse masses')
    families = []
    count = 0
    for width, nodes, rest in ((2, endpoints, rest_length), (3, triangles, rest_area)):
        if nodes.ndim != 2 or nodes.shape[1] != width or nodes.dtype.kind not in 'iu':
            raise ValueError('expected integer pairs or triples')
        if np.any(nodes < 0) or np.any(nodes >= valid.shape[1]) or np.any(np.diff(np.sort(nodes, axis=1)) == 0):
            raise ValueError('expected distinct in-range nodes')
        if rest.shape != (len(position), len(nodes)) or rest.dtype != position.dtype:
            raise ValueError('expected per-environment targets in particle precision')
        families.append((count, nodes.astype(np.intp, copy=False), rest))
        count += len(nodes)
    if colors.shape != (count,) or colors.dtype.kind not in 'iu' or np.any(colors < 0):
        raise ValueError('expected nonnegative integer colors')
    if constraint_valid.shape != (len(position), count) or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-environment constraint masks')
    active = np.zeros_like(constraint_valid)
    for group in _groups(colors, families, valid, prediction.dynamic, constraint_valid):
        for env, slots, *_ in group:
            active[env, slots] = True
    plan = _plan(colors, active, workload, int(batch_count))
    schedule = list(_schedule(plan, families))
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros(active.shape, position.dtype)
    solved = np.zeros_like(active)
    executions = np.zeros(active.shape, np.intp)
    for _ in range(iterations):
        for env, slots, nodes, target in schedule:
            index = env[:, None], nodes
            change, responsive, correction = _projection(projected[index], inv_mass[index], target)
            rows, corners = np.nonzero(prediction.dynamic[index] & responsive[:, None])
            projected[env[rows], nodes[rows, corners]] += correction[rows, corners]
            multiplier[env, slots] += change
            solved[env, slots] = responsive
            np.add.at(executions, (env, slots), 1)
    velocity = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return BalancedStep(plan, prediction.predicted_position, projected, velocity, multiplier, solved, executions)
