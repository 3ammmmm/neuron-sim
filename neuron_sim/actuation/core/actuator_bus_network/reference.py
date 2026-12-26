"""Batched resistive distribution networks with current-limited DC drives."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol


class NetworkResult(NamedTuple):
    connected: np.ndarray
    node_voltage: np.ndarray
    actuator_voltage: np.ndarray
    actuator_current: np.ndarray
    actuator_power: np.ndarray
    line_current: np.ndarray
    line_loss: np.ndarray
    source_current: np.ndarray
    source_power: np.ndarray
    regen_power: np.ndarray


def _response(nnode, sources, voltage, lines, conductance, drives):
    """Solve open circuit and unit load drops together, pinning floating islands."""
    basis = np.eye(nnode, dtype=voltage.dtype)
    start, end = lines.T
    incidence = basis[start] - basis[end]
    laplacian = incidence.T @ (conductance[..., None] * incidence)
    fixed = np.zeros(nnode, bool)
    fixed[sources] = True
    reference = np.full(laplacian.shape[:2], np.inf, dtype=voltage.dtype)
    reference[:, sources] = voltage
    adjacent = laplacian < 0
    for _ in range(nnode - 1):
        neighbors = np.where(adjacent, reference[:, None, :], np.inf)
        reference = np.minimum(reference, neighbors.min(axis=2))
    connected = np.isfinite(reference)
    reference[~connected] = 0

    free = connected & ~fixed
    matrix = laplacian * free[:, :, None] * free[:, None, :] + basis * ~free[:, :, None]
    lower, failed = _chol.factor(matrix)
    if failed.any():
        raise ValueError('singular grounded conductance matrix')
    offset = np.zeros_like(connected, dtype=voltage.dtype)
    offset[:, sources] = voltage - reference[:, sources]
    boundary = -(laplacian @ offset[..., None])
    loads = np.broadcast_to(basis[drives].T, (*free.shape, len(drives)))
    rhs = np.concatenate((boundary, loads), axis=2) * free[..., None]
    solution = _chol.solve(lower, rhs)
    return connected, incidence, reference, offset + solution[:, :, 0], solution[:, :, 1:]


def run(nnode, source_node, source_voltage, line_nodes, line_resistance, actuator_node,
        back_emf, actuator_resistance, current_limit, *, iterations=8, line_enabled=True) -> NetworkResult:
    """Solve one interval, taking ideal source voltages and motor EMFs as inputs.

    Static indices: source_node (source,), line_nodes (line, 2), actuator_node
    (drive,). source_voltage (env, source) sets float32/64 precision. Line
    and drive parameters broadcast to (env, line) and (env, drive). Use
    positive resistances, line_enabled=False to open a line, zero current
    limit to open a drive. Nodes unreachable from any source return zero.

    Start at zero load. Each sweep solves one drive at a time in input
    order with all other currents held fixed, including its own network
    drop before clipping to +/- current_limit. At equilibrium the drive
    draws clip((V - back_emf) / actuator_resistance). Final KCL holds even
    for a truncated sweep count. Line current follows endpoint order.
    Positive source watts supply the network; regen_power is the nonnegative
    return per source, already included in signed source_power (SI units).
    """
    voltage = np.asarray(source_voltage)
    dtype = voltage.dtype
    if voltage.ndim != 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32/64 source voltage matrix')
    if not np.all(np.isfinite(voltage) & (voltage > 0)):
        raise ValueError('expected positive finite source voltages')
    for count in (nnode, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError('expected positive node and sweep counts')
    nenv, nsource = voltage.shape
    sources, lines, drives = map(np.asarray, (source_node, line_nodes, actuator_node))
    if not nsource or sources.shape != (nsource,) or np.unique(sources).size != nsource:
        raise ValueError('expected distinct source nodes')
    if lines.ndim != 2 or lines.shape[1] != 2 or drives.ndim != 1:
        raise ValueError('expected line endpoint pairs and a drive node vector')
    for nodes in (sources, lines, drives):
        if nodes.dtype.kind not in 'iu' or np.any(nodes < 0) or np.any(nodes >= nnode):
            raise ValueError('invalid node index')

    def parameter(value, size):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, size))
        if not np.isfinite(array).all():
            raise ValueError('expected finite circuit parameters')
        return array

    resistance = parameter(line_resistance, len(lines))
    emf, winding, limit = (parameter(value, len(drives)) for value in (back_emf, actuator_resistance, current_limit))
    if np.any(resistance <= 0) or np.any(winding <= 0) or np.any(limit < 0):
        raise ValueError('expected positive resistances and nonnegative limits')
    enabled = np.broadcast_to(line_enabled, resistance.shape)
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean line mask')
    conductance = np.where(enabled, 1 / resistance, 0)
    connected, incidence, reference, unloaded, response = _response(nnode, sources, voltage, lines, conductance, drives)
    current = np.zeros_like(emf)
    open_voltage = reference + unloaded
    open_voltage[:, sources] = voltage
    for _ in range(iterations):
        for axis, node in enumerate(drives):
            row = response[:, node, :]
            own = row[:, axis]
            other = (row * current).sum(axis=1) - own * current[:, axis]
            request = (open_voltage[:, node] - emf[:, axis] - other) / (winding[:, axis] + own)
            current[:, axis] = np.where(connected[:, node], np.clip(request, -limit[:, axis], limit[:, axis]), 0)

    offset = unloaded - (response @ current[..., None])[..., 0]
    nodes = reference + offset
    nodes[:, sources] = voltage
    terminal = nodes[:, drives]
    flow = np.where(enabled, (offset @ incidence.T) * conductance, 0)
    supply = flow @ incidence[:, sources] + current @ (drives[:, None] == sources).astype(dtype)
    power = voltage * supply
    return NetworkResult(connected, nodes, terminal, current, terminal * current, flow,
                         resistance * flow**2, supply, power, np.maximum(-power, 0))
