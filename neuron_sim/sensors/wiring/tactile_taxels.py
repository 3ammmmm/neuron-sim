"""Binds a simulation to the tactile sensor: ``sim.query("tactile_taxels", grid=...)``.

The operator's host entry asks the simulation for its solved contacts with ``contact_report`` on the
simulation's own device (the NumPy reference on the cpu device, ``'reference'``; the kernel in the simulator
on ``'sim'``; the device-resident frame on ``'trn'``), reads the world frame of the grid's geom or site, picks the
records of the pad, keeps at most ``capacity`` of them per environment and bins them into the taxels on
the host. The contacts and frames are those of the last solved frame (the last step or
``sim.forward()``); nothing is stepped or written.
"""

from neuron_sim import ops

NAME = 'tactile_taxels'


def run(sim, device, *, grid, env_ids=None, spread=0.0, capacity=None):
    """Return the ``TactileReading`` of ``grid`` (from ``ns.sensors.taxel_grid``) for the current contacts.

    ``env_ids`` (default all), ``spread`` (Gaussian spread in m over the taxels, default none) and
    ``capacity`` (at most this many contacts of the pad per environment, deepest first; other contacts of
    the scene do not count against it; default every one) are those of the operator. ``device`` is the simulation's own: the contact query runs there.
    """
    return ops.locate(NAME, 'host').tactile_taxels(sim, grid, env_ids=env_ids, spread=spread, capacity=capacity)
