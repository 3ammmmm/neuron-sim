"""Stable first-fit contact batches with shared rigid-body velocities."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


class ColorSweep(NamedTuple):
    color: np.ndarray
    impulse: np.ndarray
    cvel: np.ndarray
    active: np.ndarray


def _batches(env, bodies, dynamic, live):
    used = {}
    batches = []
    for index in np.flatnonzero(live):
        endpoints = [used.setdefault((env[index], body), set())
                     for body in bodies[index, dynamic[index]]]
        color = 0
        while any(color in colors for colors in endpoints):
            color += 1
        for colors in endpoints:
            colors.add(color)
        if color == len(batches):
            batches.append([])
        batches[color].append(index)
    return [np.asarray(batch) for batch in batches]


def pgs_color_sweep(cvel, inv_mass, inv_inertia, body_id, arm, frame, valid, friction, iterations):
    """Scan point contacts from free velocities and zero accumulated impulses.

    World cvel (E,B,6) is angular then COM linear. Inverse mass (E,B) and
    world inverse inertia (E,B,3,3) both vanish for prescribed bodies.
    Valid (E,C) slots have distinct endpoints (E,C,2), COM arms (E,C,2,3),
    frame rows (E,C,3,3; normal then tangents) and sliding friction (E,C).
    Positive impulses act on the second body. Floats share one precision.

    Active slots have three positive diagonal responses. In slot order,
    assign the lowest color unused by either dynamic body. Return colors
    (E,C; -1 if inactive), local impulses (E,C,3), final cvel and active
    bits (E,C). Zero rounds still color the graph. Inputs are not modified.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    env, slot = np.nonzero(valid)
    bodies = body_id[env, slot]
    ends = (env[:, None], bodies)
    mass, inertia = inv_mass[ends], inv_inertia[ends]
    dynamic = (mass != 0) | inertia.any(axis=(-2, -1))
    axes = frame[env, slot]
    linear = np.stack((-axes, axes), axis=1)
    angular = np.cross(arm[env, slot, :, None, :], linear)
    rows = np.concatenate((angular, linear), axis=-1)
    spin = np.einsum('nsij,nsrj->nsri', inertia, angular)
    response = np.concatenate((spin, mass[..., None, None] * linear), axis=-1)
    diagonal = np.einsum('nsri,nsri->nr', rows, response)
    coupling = np.einsum('nsri,nsi->nr', rows[:, :, 1:], response[:, :, 0])
    batches = _batches(env, bodies, dynamic, (diagonal > 0).all(axis=1))
    color = np.full(valid.shape, -1, dtype=np.intp)
    for number, batch in enumerate(batches):
        color[env[batch], slot[batch]] = number

    velocity = cvel.copy()
    impulse = np.zeros((*valid.shape, 3), dtype=cvel.dtype)
    for _ in range(iterations):
        for batch in batches:
            contacts = env[batch], slot[batch]
            owners = env[batch, None], bodies[batch]
            snapshot = velocity[owners]
            relative = np.einsum('nsri,nsi->nr', rows[batch], snapshot)
            old = impulse[contacts]
            diag = diagonal[batch]
            normal = np.maximum(0, old[:, 0] - relative[:, 0] / diag[:, 0])
            slip = relative[:, 1:] + coupling[batch] * (normal - old[:, 0])[:, None]
            trial = old[:, 1:] - slip / diag[:, 1:]
            tangent = friction_disk_projection(normal, friction[contacts], trial, valid[contacts])
            new = np.column_stack((normal, tangent))
            impulse[contacts] = new
            change = np.einsum('nsri,nr->nsi', response[batch], new - old)
            member, side = np.nonzero(dynamic[batch])
            index = batch[member]
            velocity[env[index], bodies[index, side]] += change[member, side]
    return ColorSweep(color, impulse, velocity, color >= 0)
