"""Ranks the missing texture pages seen by each environment's cameras into one request queue per environment."""

from neuron_sim import ops


def run(sim, device, pages, weights, visible, resident, capacity):
    """Return ``TexturePageRequests`` for samples of the simulation's cameras.

    ``pages`` is ``(nenv, ncam, ..., 4)`` integer (texid, level, tile_u, tile_v) keys, ``weights`` and
    ``visible`` the matching ``(nenv, ncam, ...)`` sample weights and mask, ``resident`` the
    ``(nenv, slots, 4)`` pages already loaded; ``capacity`` is the queue length per environment.
    """
    if weights.shape[:2] != (sim._data.nenv, sim._model.ncam):
        raise ValueError(f'texture_page_requests: samples must start with (nenv, ncam) = '
                         f'{(sim._data.nenv, sim._model.ncam)}, got {weights.shape[:2]}')
    return ops.run('texture_page_requests', pages, weights, visible, resident, capacity, device=device)
