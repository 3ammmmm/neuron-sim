"""Renders every camera of every environment of the simulation from its current poses, without stepping."""

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, source_geoms

IMAGES = ('raster_depth', 'raster_geomid', 'raster_rgb', 'raster_normal')


def run(sim, device):
    """Return the four raster images of the current poses by name, each ``(nenv, ncam, height, width, ...)``.

    The poses are those of the last step or forward. On ``reference`` and ``sim`` the published images of the
    simulation are left as they are. On ``trn`` the batch stays on the device, so the render is written
    into the published raster fields and read back from them.

    ``raster_geomid`` holds MJCF geom ids, -1 where nothing is hit. On a Sim with contact
    ``Options(nonconvex=...)`` every convex piece of a split mesh is reported as its MJCF geom, as contacts
    are. The published ``raster_geomid`` field stores the model (piece) ids; ``sim.read`` reports MJCF ids too.
    """
    result = ops.run('batch_camera', sim._model, sim._data, device=device)
    if device == 'trn':
        images = sim._read(*IMAGES)  # piece ids as stored; mapped once below
    else:
        images = {name: getattr(result, name).copy() for name in IMAGES}
    if decomposed(sim._model):
        images['raster_geomid'] = source_geoms(sim._model, images['raster_geomid'])
    return images
