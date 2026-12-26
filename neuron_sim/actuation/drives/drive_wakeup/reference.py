"""Commit control history and wake dynamic bodies on the current island graph."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.sleep.sleep_island_remap import reference as sleep_island_remap


class DriveWakeup(NamedTuple):
    reference: np.ndarray
    changed: np.ndarray
    source: np.ndarray
    body_island: np.ndarray
    island_source: np.ndarray
    wake: np.ndarray
    resumed: np.ndarray
    active: np.ndarray
    asleep: np.ndarray
    quiet_time: np.ndarray


def run(ctrl, reference, enabled, transmission, body_island, quiet_time, asleep, edges, valid, *, reset=False):
    """Compare applied commands exactly, then commit once, without changing inputs.

    ctrl and reference are (nenv, nu); enabled broadcasts to that shape.
    transmission is (nu, nbody) or (nenv, nu, nbody), a boolean support
    mask or signed weights in control precision. Only dynamic bodies are
    represented. Disabled drives hold history. Enabled drives commit even
    with empty support, but only supported changes count as events. A scalar
    or per-environment reset seeds all references from ctrl without a pulse;
    body state comes from the caller, including on reset.

    Body fields and current edges follow sleep_island_remap.run. source is
    indexed by environment, drive, body; island_source by environment,
    drive, current island (padded to nbody). Drives never link islands.
    wake includes mixed-state merges; resumed marks only newly active bodies.
    Feed reference, body_island, quiet_time and asleep into the next frame.
    """
    if ctrl.ndim != 2 or reference.shape != ctrl.shape or ctrl.dtype not in (np.float32, np.float64):
        raise ValueError('expected matching (nenv, nu) float controls')
    if reference.dtype != ctrl.dtype or quiet_time.dtype != ctrl.dtype:
        raise ValueError('expected matching control and timer precision')
    if asleep.ndim != 2 or len(asleep) != len(ctrl):
        raise ValueError('expected (nenv, nbody) sleep state')
    enabled = np.broadcast_to(enabled, ctrl.shape)
    reset = np.broadcast_to(reset, (len(ctrl),))[:, None]
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset masks')
    shape = (*ctrl.shape, asleep.shape[1])
    if transmission.shape not in (shape, shape[1:]) or transmission.dtype not in (np.bool_, ctrl.dtype):
        raise ValueError('expected boolean or control-precision drive-to-body transmission')
    commit = enabled | reset
    if not (np.isfinite(ctrl[commit]).all() and np.isfinite(reference[enabled & ~reset]).all()
            and np.isfinite(transmission).all()):
        raise ValueError('expected finite commands, compared references and transmission')

    event = enabled & ~reset & (ctrl != reference)
    source = event[..., None] & (transmission != 0)
    islands = sleep_island_remap.run(body_island, quiet_time, asleep, edges, valid, source.any(axis=1))
    island_source = source @ islands.members.swapaxes(1, 2)
    return DriveWakeup(np.where(commit, ctrl, reference), source.any(axis=2), source, islands.body_island,
                       island_source, islands.wake, asleep & islands.wake, ~islands.asleep,
                       islands.asleep, islands.quiet_time)
