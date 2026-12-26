"""Joint synchronization through implicit relative phase and rate feedback."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd


class SyncResult(NamedTuple):
    unlimited_force: np.ndarray
    edge_force: np.ndarray
    qfrc_actuator: np.ndarray
    qvel: np.ndarray


def step(inertia, qpos, qvel, edges, ratio, target_phase, target_velocity, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, qfrc_applied=0, torque_limit=np.inf):
    """Solve a frozen graph of scalar joints with unwrapped phases.

    SPD inertia (nenv, nv, nv) sets precision. Each shared edge (a, b) in
    edges (nedge, 2) measures q[b] - ratio * q[a] and the same difference
    of velocities. Edge parameters broadcast to (nenv, nedge), joint data
    to (nenv, nv); timestep is scalar or per environment.

    Jointly evaluate PD at the implicit end state with fixed targets. Clip
    edge forces, sum both endpoint contributions, then apply symmetric joint
    torque limits. Return raw and clipped edge forces, submitted joint torque
    (excluding external loads), and actual end velocity without refitting.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or inertia.shape[1] != inertia.shape[2] or dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32/64 inertia (nenv, nv, nv)")
    nenv, nv = inertia.shape[:2]
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in "iu":
        raise ValueError("Expected integer edges (nedge, 2)")
    source, dest = edges.T
    if np.any(edges < 0) or np.any(edges >= nv) or np.any(source == dest):
        raise ValueError("Expected distinct in-range endpoints")
    ratio = np.broadcast_to(np.asarray(ratio, dtype=dtype), (nenv, len(edges)))
    if not np.isfinite(ratio).all() or np.any(ratio == 0):
        raise ValueError("Expected finite nonzero transmission ratios")
    qpos, qvel, limit = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, nv))
                         for value in (qpos, qvel, torque_limit))
    if not np.all(limit >= 0):
        raise ValueError("Expected nonnegative joint torque limits")

    moment = np.zeros((nenv, len(edges), nv), dtype=dtype)
    rows = np.arange(len(edges))
    moment[:, rows, source] = -ratio
    moment[:, rows, dest] = 1
    phase = qpos[:, dest] - ratio * qpos[:, source]
    velocity = qvel[:, dest] - ratio * qvel[:, source]
    raw, force, load, delta = transmission_pd.step(
        inertia, moment, phase, velocity, target_phase, target_velocity, kp, kd, timestep,
        force_min, force_max, enabled, qfrc_applied,
    )
    if np.any(np.abs(load) > limit):
        load = np.clip(load, -limit, limit)
        dt = np.asarray(timestep, dtype=dtype).reshape(-1, 1)
        delta = transmission_pd._solve(inertia, dt * (load + np.asarray(qfrc_applied, dtype=dtype)))
    return SyncResult(raw, force, load, qvel + delta)
