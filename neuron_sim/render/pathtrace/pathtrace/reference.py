"""Path traced images of every camera, every stage in NumPy on the host (device "reference").

``render`` runs the wavefront driver ``host.trace`` with the NumPy reference of every stage: random numbers,
intersection, the surface lookup and the cutout test, light sampling, the light pdf and the light of escaping
rays, surface evaluation and sampling, the emission, direct-light and advance steps of the integrator, the film
and its passes, the camera lens rays, temporal blending, the denoising filter and tone mapping. See ``host`` for
the steps of one sample pass and of the finish.
"""

from neuron_sim.render.core.camera_lens import reference as _camera_lens
from neuron_sim.render.pathtrace.pathtrace.host import Stages, trace
from neuron_sim.render.pathtrace.pathtrace_bsdf import reference as _bsdf
from neuron_sim.render.pathtrace.pathtrace_denoise import reference as _denoise
from neuron_sim.render.pathtrace.pathtrace_film import reference as _film
from neuron_sim.render.pathtrace.pathtrace_integrate import reference as _integrate
from neuron_sim.render.pathtrace.pathtrace_intersect import reference as _intersect
from neuron_sim.render.pathtrace.pathtrace_light_sample import reference as _light_sample
from neuron_sim.render.pathtrace.pathtrace_random import reference as _random
from neuron_sim.render.pathtrace.pathtrace_surface import reference as _surface

_STAGES = Stages(
    random=_random.random_uniforms,
    intersect=_intersect.intersect,
    surface=_surface.surface,
    cutout=_surface.cutout,
    light_sample=_light_sample.light_sample,
    light_pdf=_light_sample.light_pdf,
    light_miss=_light_sample.light_miss,
    bsdf_evaluate=_bsdf.evaluate,
    bsdf_sample=_bsdf.sample,
    emission=_integrate.emission,
    direct=_integrate.direct,
    advance=_integrate.advance,
    accumulate=_film.accumulate,
    accumulate_aov=_film.accumulate_aov,
    resolve=_film.resolve,
    camera_rays=_camera_lens.rays,
    denoise=_denoise.atrous,
    temporal=_denoise.temporal,
    tonemap=_film.tonemap,
)


def render(m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings=None, env=None, *,
           first_sample=0, history=None):
    """Path trace every camera of every environment; return the outputs named by ``settings.outputs``.

    m             the model; every camera must have the same resolution.
    geom_xpos     (nenv, ngeom, 3) geom positions; geom_xmat (nenv, ngeom, 3, 3) or (nenv, ngeom, 9) rotations.
    cam_xpos      (nenv, ncam, 3) camera positions; cam_xmat (nenv, ncam, 3, 3) or (nenv, ncam, 9) rotations.
    light_xpos    (nenv, nlight, 3) light positions; light_xdir (nenv, nlight, 3) light directions.
    settings      a ``PathTrace`` (default ``PathTrace()``).
    env           (nenv,) stable integer environment ids that key the random numbers (default ``arange(nenv)``).
    first_sample  integer >= 0: the random sample counter of the first sample pass (0 by default).
    history       the ``'history'`` of the previous frame for temporal denoising, or None.

    Returns the dict of ``host.finish``: by default ``linear`` float32 radiance and ``srgb`` uint8 sRGB, both
    ``(nenv, ncam, height, width, 3)``; the other outputs (``albedo``, ``normal``, ``depth``,
    ``segmentation``, ``denoised``, ``denoised_srgb``) when ``settings.outputs`` names them, and ``'history'``
    with temporal denoising.

    What runs where: everything runs on the host. Every stage is its NumPy reference; the host also compacts
    the live paths between bounces (with ``settings.resident`` it keeps every lane in place and masks the dead
    ones instead, which gives the same image and is the reference of the resident loop of the kernel role),
    re-traces cutouts, reprojects earlier frames and encodes sRGB. The scene tables are built once per model and
    settings and cached on the model. Float32 and float64 poses are accepted. On "simulator" and "trainium" the
    kernel ``render`` runs instead: the same driver with every stage's math in its NKI kernel; on "trainium"
    each stage kernel is a standalone launch on a NeuronCore through ``runtime.executor``.
    """
    return trace(_STAGES, m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings, env,
                 first_sample=first_sample, history=history)
