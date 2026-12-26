"""Binds the simulation's current poses to the range scans: ``sim.query("range_scan", scan=..., ...)``.

Three kinds of scan, all on the world poses of the last kinematics pass (the start of the last step, or the
last ``sim.forward()``; ``refresh=True`` runs ``sim.forward()`` first):

- ``scan="lidar"``: beams from one site at azimuth and elevation angles in the site frame;
- ``scan="height"``: a grid of beams looking down the site's -Z axis, offset in the site's XY plane;
- ``scan="depth"``: the axial depth images of the model's cameras (the batch camera).

Lidar and height scans run the operator's host entry on the simulation's own device: the NumPy reference on
the cpu device (``'reference'``) and the kernel in the simulator on ``'sim'``, both on the frame the
simulation holds. On ``'trn'`` the frame stays on the device, so the four pose fields are read back into a
host snapshot of the model without its topic declarations (made once per simulation, so the scan program
is compiled once per scan pattern) and the scan kernel runs on that snapshot. Depth images come from the
``batch_camera`` query of the render topic.

The rangefinder sensors of the model are not computed here: every step computes them into ``sensordata``.
Nothing is stepped or written, except the kinematics that ``refresh=True`` recomputes and, on trainium, the
published raster fields that the depth scan renders into (as ``sim.query("batch_camera")`` does there).
"""

import dataclasses
from numbers import Real

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

NAME = 'range_scan'
SCANS = ('lidar', 'height', 'depth')
NEEDS = {'lidar': ('site', 'azimuth'), 'height': ('site', 'x', 'y'), 'depth': ()}
TAKES = {'lidar': ('site', 'azimuth', 'elevation', 'minimum', 'maximum'),
         'height': ('site', 'x', 'y', 'minimum', 'maximum'), 'depth': ('camera',)}


def run(sim, device, *, scan, site=None, azimuth=None, elevation=None, x=None, y=None, minimum=None,
        maximum=None, camera=None, env_ids=None, refresh=False):
    """Scan the current scene with beams from a site, or read the cameras' depth images.

    Parameters
    ----------
    sim : Sim
        The simulation (given by the query row).
    device : str
        The simulation's device code (given by the query row).
    scan : str
        ``"lidar"``, ``"height"`` or ``"depth"``.
    site : str or int, optional
        The site the beams start from (lidar and height; required there). A full model name, a short name
        after a scene entity prefix (``"lidar_mount"`` finds ``"robot/lidar_mount"`` when exactly one site
        ends with it), or a site id. Beams do not hit the geoms of the site's own body.
    azimuth : sequence of float, optional
        Lidar beam angles in radians in the site frame, from +X towards +Y (required for lidar).
    elevation : sequence of float, optional
        Lidar only: beam angles in radians above the site's XY plane, towards +Z (default ``(0.0,)``: one
        ring).
    x, y : sequence of float, optional
        Height-scan offsets in metres along the site's X and Y axes (both required for height).
    minimum, maximum : float, optional
        Lidar and height only: hits are clamped to ``[minimum, maximum]`` metres (default 0 and infinity);
        ``0 <= minimum <= maximum``.
    camera : str or int, optional
        Depth only: one camera by name (scene prefixes resolved like ``site``) or id; default every camera.
    env_ids : sequence of int, optional
        Environments to return, in the order given; default all.
    refresh : bool, optional
        Run ``sim.forward()`` first so the poses follow the current ``qpos`` (default False).

    Returns
    -------
    dict of str to numpy.ndarray
        Lidar: ``"distance"`` ``(n, len(elevation), len(azimuth))`` of the Sim dtype, the travel along each
        beam, and ``"geom"`` of the same shape, int32, the id of the geom hit. On a Sim with split meshes
        (contact ``Options(nonconvex=...)``) it is the MJCF geom id, as ``sim.read`` gives. Height: the same
        keys with shape ``(n, len(y), len(x))``; the distance is the travel along the site's -Z axis, not
        the altitude of the hit. A beam that hits nothing is -1 in both arrays. Depth: ``"depth"`` ``(n, ncam, height,
        width)``, or ``(n, height, width)`` for one camera, the axial depth along each camera's viewing axis
        (-1 where the pixel sees no geometry). ``n`` is ``len(env_ids)``.

    Raises
    ------
    OptionsError
        ``scan`` is not one of the three kinds, an argument the kind needs is missing, or ``site``,
        ``azimuth``, ``elevation``, ``x``, ``y``, ``minimum``, ``maximum`` or ``camera`` is given to a kind
        that does not use it (also a ValueError).
    InvalidArgumentError
        The scan axes are empty, not one-dimensional or not finite, or the bounds are out of order
        (also a ValueError); the original error is the cause.
    InvalidTypeError
        A bound is not a real number, or bad ``env_ids`` (also a TypeError).
    UnknownNameError
        No site or camera has that name, or several end with that short name (also a KeyError).
    OutOfRangeError
        A site or camera id, or an entry of ``env_ids``, is out of range (also an IndexError).
    CameraError
        Depth on a model without cameras (also a ValueError).
    """
    from neuron_sim.errors import OptionsError, unknown

    if not isinstance(scan, str) or scan not in SCANS:
        raise OptionsError(unknown('scan kind', scan, SCANS))
    given = {'site': site, 'azimuth': azimuth, 'elevation': elevation, 'x': x, 'y': y, 'minimum': minimum,
             'maximum': maximum, 'camera': camera}
    _check_arguments(scan, given)
    elevation = (0.0,) if elevation is None else elevation
    minimum = 0.0 if minimum is None else minimum
    maximum = float('inf') if maximum is None else maximum
    ids = sim._env_ids(env_ids, explain=True)
    if scan == 'depth':
        index = _camera(sim, camera)
        if refresh:
            sim.forward()
        depth = sim.query('batch_camera')['raster_depth']
        return {'depth': depth[ids] if index is None else depth[ids, index]}
    site_id, axes, low, high, entry = _beams(sim, scan, site, (azimuth, elevation) if scan == 'lidar' else (x, y),
                                             minimum, maximum)
    if refresh:
        sim.forward()
    model, data = _frame(sim, device)
    distance, geom = entry(model, data, site_id, *axes, minimum=low, maximum=high, device=device)
    # the host entry names model (piece) geoms; users see MJCF geom ids, as sim.read and contact_report give
    geom = source_geoms(sim._model, np.asarray(geom).astype(np.int32, copy=False))
    return {'distance': np.asarray(distance)[ids], 'geom': geom[ids]}


def _check_arguments(scan, given):
    """Refuse a missing argument the scan kind needs, and an argument that belongs to another kind."""
    from neuron_sim.errors import OptionsError

    missing = [name for name in NEEDS[scan] if given[name] is None]
    if missing:
        raise OptionsError(f'range_scan scan={scan!r} needs {" and ".join(missing)}')
    stray = [name for name, value in given.items() if value is not None and name not in TAKES[scan]]
    if stray:
        raise OptionsError(f'range_scan scan={scan!r} does not take {" or ".join(stray)}')


def _beams(sim, scan, site, axes, minimum, maximum):
    """Check a lidar or height scan before any device work: ``(site_id, axes, minimum, maximum, entry)``.

    The beam pattern is built and validated here with the operator's own static helpers, so every
    ``ValueError`` they raise becomes an ``InvalidArgumentError`` and the device call only sees valid input.
    ``entry`` is the operator's host function for the kind.
    """
    from neuron_sim.errors import InvalidArgumentError
    from neuron_sim.sim import element_id

    site_id = element_id(sim._model, 'site', site)
    low, high = _bound(minimum, 'minimum'), _bound(maximum, 'maximum')
    static = ops.locate(NAME, 'static')
    host = ops.locate(NAME, 'host')
    make, entry = (static.angles, host.lidar) if scan == 'lidar' else (static.grid, host.height_scan)
    try:
        make(site_id, *axes, minimum=low, maximum=high).validate(sim._model)
    except ValueError as error:
        raise InvalidArgumentError(f'range_scan scan={scan!r}: {error}') from error
    return site_id, axes, low, high, entry


def _bound(value, name):
    """``value`` as a float; a bool or a non-number is an InvalidTypeError."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f'range_scan {name} must be a real number, got {type(value).__name__}')
    return float(value)


def _camera(sim, camera):
    """The camera id ``camera`` names, or None for every camera; a model without cameras is a CameraError."""
    if not sim._model.ncam:
        from neuron_sim.errors import CameraError

        raise CameraError("range_scan scan='depth' needs a camera; the model has none")
    if camera is None:
        return None
    from neuron_sim.sim import element_id

    return element_id(sim._model, 'camera', camera)


def _frame(sim, device):
    """``(model, data)`` the host scan entry reads on ``device``.

    On the cpu device and in the simulator these are the simulation's own model and frame. On trainium they
    are a model copy without topic declarations, kept on the simulation's model so its scan programs are
    built once, and a host batch of that copy holding the current poses read back from the device.
    """
    if device != 'trn':
        return sim._model, sim._data
    from neuron_sim.runtime import loader, plan

    def strip():
        stat = {key: value for key, value in sim._model.stat.items() if key != plan.EXTENSION_KEY}
        return dataclasses.replace(sim._model, stat=stat)

    base = sim._model.cache((__name__, 'scan_model'), strip)
    poses = sim.read(*ops.locate(NAME, 'static').POSE)
    return base, loader.make_data(base, sim.nenv, np.float32).replace(**poses)
