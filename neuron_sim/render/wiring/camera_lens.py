"""Pinhole and fisheye camera lenses of the simulation: world points to pixels, or pixels to world rays."""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, cam_xpos, cam_xmat, device, points=None, pixels=None, lenses=None):
    """Project ``points`` or cast rays through ``pixels`` with the current camera poses.

    ``points`` is ``(nenv, ncam, nsample, 3)`` world positions; the result maps ``pixels`` (column, row,
    top left (0, 0)) and ``valid``. ``pixels`` is ``(nenv, ncam, nsample, 2)``; the result maps the world
    ray origins ``ray_pnt``, unit directions ``ray_vec`` and ``valid``. Give exactly one of the two.
    ``lenses`` maps camera ids to ``Lens``; other cameras are pinhole with the model's ``cam_fovy``.
    """
    if (points is None) == (pixels is None):
        raise ValueError('camera_lens: give either points or pixels')
    batch = SimpleNamespace(nenv=len(cam_xpos), dtype=cam_xpos.dtype, cam_xpos=cam_xpos, cam_xmat=cam_xmat)
    if pixels is None:
        query = ops.entry('camera_lens', 'project', 'project')(sim._model, batch, points, lenses, device=device)
        return {'pixels': query.pixels, 'valid': query.valid}
    query = ops.run('camera_lens', sim._model, batch, pixels, lenses, device=device)
    return {'ray_pnt': query.ray_pnt, 'ray_vec': query.ray_vec, 'valid': query.valid}
