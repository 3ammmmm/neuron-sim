"""Batched sleep step for dynamic bodies with COM loads and sleep-only links."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.island_sleep_update import reference as island_sleep_update
from neuron_sim.solver.sleep.sleep_commit import reference as sleep_commit
from neuron_sim.solver.sleep.sleep_island_remap import reference as sleep_island_remap


class SleepFrame(NamedTuple):
    state: sleep_commit.SleepState
    quiet_time: np.ndarray
    body_island: np.ndarray
    source: np.ndarray
    wake: np.ndarray
    active: np.ndarray
    first_awake: np.ndarray
    seed: np.ndarray
    flags: np.ndarray


def sleep_step(state, quiet_time, edges, valid, xfrc_applied, inv_mass, inv_inertia, *,
               dt, sleep_duration, linear_threshold, angular_threshold):
    """Advance once; carry state and quiet_time, never the previous connectivity.

    Each nonzero one-frame wrench explicitly requests wake. Links propagate
    activity, not impulses. No gravity, contacts or other solver accelerations.
    Body columns are persistent identities; flags diagnose this frame only.
    """
    source = np.any(xfrc_applied != 0, axis=-1)
    labels = np.full(quiet_time.shape, -1, np.int32)
    islands = sleep_island_remap.run(labels, quiet_time, state.sleeping, edges, valid, source)
    fixed = np.zeros_like(state.sleeping)
    velocity = np.where(state.sleeping[..., None], 0, state.qvel)
    decision = island_sleep_update.run(
        islands.body_island, ~fixed, velocity[..., :3], velocity[..., 3:], linear_threshold,
        angular_threshold, sleep_duration, dt, quiet_time, state.sleeping, islands.wake,
        edges[:, :0], valid[:, :0])
    active = ~decision.asleep
    seed = sleep_commit.solver_seed(state, islands.wake, active, fixed, decision.flags)
    updated = sleep_commit.run(
        state, np.zeros_like(state.qvel), xfrc_applied, inv_mass, inv_inertia, dt,
        wake=islands.wake, active=active, fixed=fixed, flags=decision.flags)
    return SleepFrame(updated, decision.quiet_time, islands.body_island, source, islands.wake,
                      active, state.sleeping & active, seed, decision.flags)
