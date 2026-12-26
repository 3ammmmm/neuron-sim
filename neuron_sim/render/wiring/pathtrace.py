"""Path traced images of every camera of the simulation: on request, and inside the step loop.

``sim.query('pathtrace', ...)`` calls :func:`run`. The settings are the ``settings=`` given to the call,
else ``Options.pathtrace`` of the attached render topic, else ``PathTrace()``; keyword arguments named
like ``PathTrace`` fields replace single fields (``sim.query('pathtrace', spp=4)``). ``latest=True`` returns
the frame the step loop made last instead of rendering.

``Options(pathtrace=PathTrace(every=N))`` with ``N >= 1`` switches on the render term ``pathtrace_frames``,
whose entry is :func:`frame`: after every N-th step it renders every camera of every environment with the
attached settings and keeps the result in the render solver's frame store (``sim.solver('render').pathtrace``,
a ``pathtrace_frames.host.Frames``).

What runs where: on ``reference`` every stage of the path tracer is its NumPy reference on the host. On
``simulator`` and ``trainium`` every stage's math is its NKI kernel (simulated, or launched one kernel at a
time on a NeuronCore, inputs uploaded and outputs downloaded at every launch); between kernels the host
compacts the live rays and encodes sRGB. With ``PathTrace(resident=True)`` the path state and the film stay on
the device for the whole render instead. The scene tables (mesh tiles, materials, lights) are built once on
the host per model and settings and cached on the model. The step-loop term counts every step and reads the
poses from the batch (``sim.read``) only on due steps, so the steps between frames copy nothing from the device.
"""

import dataclasses

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, source_geoms
from neuron_sim.render.pathtrace.pathtrace_scene.static import PathTrace

_FIELDS = tuple(field.name for field in dataclasses.fields(PathTrace))
# Batch fields the renderer reads, in the order of the arguments of ``ops.run('pathtrace', ...)``.
_POSES = ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir')
_NO_FRAME = ('pathtrace: no frame was made inside the step loop; attach Options(pathtrace=PathTrace(every=N)) '
             'with N >= 1 and step')


def _solver(sim):
    """The attached render solver, or None when the topic is not attached."""
    try:
        return sim.solver('render')
    except KeyError:
        return None


def _attached(sim):
    """``Options.pathtrace`` of the attached render topic, or None when the topic is not attached or it is unset."""
    solver = _solver(sim)
    return None if solver is None else getattr(solver.options, 'pathtrace', None)


def _frames(sim):
    """The frame store of the attached render solver (``pathtrace_frames.host.Frames``), or None."""
    solver = _solver(sim)
    return None if solver is None else getattr(solver, 'pathtrace', None)


def _settings(sim, settings, fields):
    """The settings of one call: the given or attached ``PathTrace`` (else ``PathTrace()``), ``fields`` replaced."""
    if settings is None:
        settings = _attached(sim)
        if settings is None:
            settings = PathTrace()
    elif not isinstance(settings, PathTrace):
        raise TypeError(f'pathtrace: settings must be a PathTrace, not {type(settings).__name__}')
    unknown = sorted(set(fields) - set(_FIELDS))
    if unknown:
        raise ValueError(f'pathtrace: unknown arguments {", ".join(unknown)}; the query takes settings, env_ids, '
                         f'latest, history and the PathTrace fields {", ".join(_FIELDS)}')
    if 'denoise' in fields and 'outputs' not in fields and settings.outputs == _default_outputs(settings.denoise):
        # Default outputs follow the new denoise setting (the denoised pair comes and goes with it).
        fields = {**fields, 'outputs': None}
    return dataclasses.replace(settings, **fields) if fields else settings


def _default_outputs(denoise):
    """The outputs ``PathTrace(outputs=None)`` stands for with this ``denoise``."""
    return ('linear', 'srgb') + (('denoised', 'denoised_srgb') if denoise is not None else ())


def run(sim, device, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings=None,
        env_ids=None, latest=False, history=None, **fields):
    """Path trace every camera of the selected environments and return the outputs of the settings.

    The result holds exactly the names of ``settings.outputs``; by default ``linear`` (float32 radiance) and
    ``srgb`` (its uint8 sRGB encoding), both ``(nenv, ncam, height, width, 3)`` with ``nenv`` the number of
    selected environments (every camera of the model has the same resolution). Further outputs, when named:
    ``albedo``, ``normal`` (world), ``denoised`` float32 images, ``denoised_srgb`` uint8, ``depth`` float32
    ``(nenv, ncam, height, width)`` (axial distance, -1 where nothing is hit) and ``segmentation`` int32 MJCF geom
    ids (-1 where nothing is hit; with contact ``Options(nonconvex=...)`` every convex piece of a split mesh is
    reported as its MJCF geom). With temporal denoising (``Denoise(temporal=True)``) it adds ``'history'``; pass
    it back as ``history=`` with the same cameras and environments to accumulate frames.

    ``settings`` is a ``PathTrace``; without it the attached ``Options.pathtrace`` is used, or ``PathTrace()``.
    ``fields`` replace single ``PathTrace`` fields; an unknown name raises ValueError. ``env_ids`` selects
    environments (all by default); each environment keeps its index as the key of its random numbers, so the
    image of an environment does not depend on which others are rendered with it.

    ``latest=True`` renders nothing: it returns the frame the step loop made last (``PathTrace(every=N)`` in
    ``Options.pathtrace``) for the selected environments, with the outputs of the attached settings and
    ``'step'``, the number of steps counted when it was made. It takes no ``settings``, ``history`` or fields,
    and raises ValueError when no frame was made yet.

    The lights are those of ``PathTrace`` (model lights, ``PathTrace.lights``, emissive geoms, the environment
    or ``background``); there is no headlight or ambient light, so a model without lights renders black under
    the default black background. The poses are those of the last step or forward. On ``reference`` every
    stage runs as its NumPy reference on the host; on ``simulator`` and ``trainium`` every stage runs as its NKI
    kernel, one launch per stage and bounce with the host compacting rays in between, or, with
    ``resident=True``, with the path state kept on the device.
    """
    if isinstance(latest, (bool, np.bool_)):
        latest = bool(latest)
    else:
        raise TypeError(f'pathtrace: latest must be True or False, not {type(latest).__name__}')
    if latest:
        if settings is not None or history is not None or fields:
            raise ValueError('pathtrace: latest=True returns the stored frame as the step loop rendered it; it '
                             'takes no settings, history or PathTrace fields')
        frames = _frames(sim)
        if frames is None:
            raise ValueError(_NO_FRAME)
        return frames.select(None if env_ids is None else sim._env_ids(env_ids))
    settings = _settings(sim, settings, fields)
    ids = sim._env_ids(env_ids)
    if env_ids is not None:
        geom_xpos, geom_xmat = geom_xpos[ids], geom_xmat[ids]
        cam_xpos, cam_xmat = cam_xpos[ids], cam_xmat[ids]
        light_xpos, light_xdir = light_xpos[ids], light_xdir[ids]
    env = ids.astype(np.uint32)
    result = ops.run('pathtrace', sim._model, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir,
                     settings, env, device=device, history=history)
    return _source_ids(sim, result)


def _source_ids(sim, result):
    """``result`` as a new dict with ``segmentation`` holding MJCF geom ids.

    On a model with decomposed meshes (contact ``Options(nonconvex=...)``) the renderer hits convex pieces, whose
    model ids differ from the MJCF ids; every piece is reported as the geom it was split from, as contacts and
    ``sim.read('raster_geomid')`` are. The ``'history'`` of temporal denoising keeps the piece ids it matches
    pixels with, so it is passed back unchanged.
    """
    result = dict(result)
    if 'segmentation' in result and decomposed(sim._model):
        result['segmentation'] = source_geoms(sim._model, result['segmentation'])
    return result


def frame(sim, device):
    """Entry of the render term ``pathtrace_frames``: after a due step, render every camera and keep the frame.

    Called after every step when ``Options.pathtrace`` has ``every >= 1``. It counts the step with
    ``Frames.due``; on every ``every``-th step it reads the poses of that step (``sim.read``) and path traces
    every camera of every environment with the attached settings, with the random sample counters starting at
    ``frame * spp`` (so frames never repeat their noise) and, with temporal denoising, the history of the
    previous frame. The result is kept with ``Frames.store`` and returned; on other steps it returns None and
    reads nothing from the batch. Runs where
    ``sim.query('pathtrace')`` runs (see :func:`run`). Raises ValueError when the render topic has no
    ``Options.pathtrace`` with ``every >= 1``.
    """
    frames = _frames(sim)
    if frames is None or frames.every < 1:
        raise ValueError(_NO_FRAME)
    if not frames.due():
        return None
    poses = sim.read(*_POSES)
    env = sim._env_ids(None).astype(np.uint32)
    result = ops.run('pathtrace', sim._model, *(poses[name] for name in _POSES),
                     frames.settings, env, device=device, first_sample=frames.first_sample,
                     history=frames.history if frames.temporal else None)
    return frames.store(_source_ids(sim, result), frames.count)
