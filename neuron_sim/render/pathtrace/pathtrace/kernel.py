"""Path traced images of every camera, the math of every stage in NKI kernels (devices "simulator" and
"trainium").

``render`` runs the wavefront driver ``host.trace`` with the device entries of the stage kernels: random numbers,
intersection (primitive hits, mesh bounds, candidate triangles), the surface lookup and the cutout test, light
sampling, the light pdf and the light of escaping rays, surface evaluation and sampling, the emission,
direct-light and advance steps of the integrator, film accumulation, its passes and resolve, the camera lens
rays, temporal blending, the denoising filter and tone mapping. The pass resolve, the reprojection of earlier
frames and the sRGB encoding are the NumPy ones on the host on every device.

``resident`` is the form that keeps the path state and the film on the device for every bounce and sample.
"""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.core.camera_lens import kernel as _camera_lens
from neuron_sim.render.pathtrace.pathtrace.host import (
    Stages, _empty, _environments, _first_sample, _miss_lights, _needs, _poses, finish, trace,
)
from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel as _bsdf
from neuron_sim.render.pathtrace.pathtrace_denoise import kernel as _denoise
from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency
from neuron_sim.render.pathtrace.pathtrace_device.static import LANES, Lanes
from neuron_sim.render.pathtrace.pathtrace_film import kernel as _film
from neuron_sim.render.pathtrace.pathtrace_film.static import AOV_WIDTH
from neuron_sim.render.pathtrace.pathtrace_integrate import kernel as _integrate
from neuron_sim.render.pathtrace.pathtrace_intersect import kernel as _intersect
from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel as _light_sample
from neuron_sim.render.pathtrace.pathtrace_light_sample.static import BINDING as _LIGHT_SAMPLE
from neuron_sim.render.pathtrace.pathtrace_random import kernel as _random
from neuron_sim.render.pathtrace.pathtrace_random.static import BLOCK_BSDF, BLOCK_CAMERA, BLOCK_LIGHT
from neuron_sim.render.pathtrace.pathtrace_scene import host as _scene
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, PathTrace
from neuron_sim.render.pathtrace.pathtrace_surface import kernel as _surface
from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel as _wavefront
from neuron_sim.runtime import conv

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


def _float32(name, value):
    """``value`` as a float32 array; TypeError for arrays that do not hold real numbers."""
    array = np.asarray(value)
    if array.dtype.kind != 'f':
        raise TypeError(f'pathtrace: {name} must hold floating point numbers, got {array.dtype}')
    return np.ascontiguousarray(array, dtype=np.float32)


def render(m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings=None, env=None, *,
           first_sample=0, history=None):
    """Path trace every camera of every environment with the stage kernels; return the outputs of the settings.

    Same arguments, checks and result as the reference ``render``: by default ``linear`` float32 radiance and
    ``srgb`` uint8 sRGB, both ``(nenv, ncam, height, width, 3)``, and every other output ``settings.outputs``
    names (plus ``'history'`` with temporal denoising). The pose arrays are cast to float32 (the kernels take
    float32 only); arrays that do not hold floating point numbers raise TypeError. ``settings.resident`` hands
    the call to ``resident``.

    What runs where: the math of every stage runs in its NKI kernel, one launch per stage and per bounce (and per
    batch of rays) through ``Kernel.simulate_batch``. On "simulator" the launches run in the NKI simulator. On
    "trainium" each stage kernel is a standalone launch on a NeuronCore through ``runtime.executor``, which
    uploads its inputs and downloads its outputs every time. Between the kernels the host
    compacts the live paths, gathers the candidate (ray, mesh tile) rows, keeps the nearest triangle of each ray,
    re-traces the rays an alpha cutout lets through, and after the last sample resolves the passes, reprojects
    the previous frame and encodes sRGB. The scene tables are built once per model and settings on the host and
    cached on the model.
    """
    if isinstance(settings, PathTrace) and settings.resident:
        return resident(m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings, env,
                        first_sample=first_sample, history=history)
    poses = (_float32(name, value) for name, value in (
        ('geom_xpos', geom_xpos), ('geom_xmat', geom_xmat), ('cam_xpos', cam_xpos), ('cam_xmat', cam_xmat),
        ('light_xpos', light_xpos), ('light_xdir', light_xdir)))
    return trace(_STAGES, m, *poses, settings, env, first_sample=first_sample, history=history)


def resident(m, geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir, settings=None, env=None, *,
             first_sample=0, history=None):
    """Path trace with the rays, the path state and the film kept on the device for every bounce and sample.

    Same arguments, checks and result as ``render`` (and the reference ``render``): the outputs of
    ``settings.outputs``, plus ``'history'`` with temporal denoising. ``render`` hands a call here when
    ``settings.resident`` is set; a direct call renders this way whatever ``settings.resident`` says.

    Layout. Every pixel of every environment owns one lane of the ``pathtrace_device.static.Lanes`` layout for
    the whole call: ``G`` groups of 128 lanes per launch, one environment per group. ``G`` is the largest power of
    two (at most 8, and no more than the tiles need) for which every stage kernel builds
    (``Residency.fit``). Nothing is compacted: a path that ends keeps its lane, its throughput is 0 and every
    later step leaves its radiance as it is. Every stage runs on every lane with lane masks.

    What runs where. Every launch goes through one ``pathtrace_device.kernel.Residency``: in the NKI simulator on
    "simulator", on a NeuronCore on "trainium" (the device of the enclosing ``runtime.executor`` scope). Per
    sample pass: the camera uniforms (when ``jitter``) and the camera rays (``pathtrace_wavefront``); per bounce
    the fused intersection and, with alpha cutouts, ``cutout_layers`` rounds of cutout test, step and re-trace
    and merge; the hit setup and the surface lookup; at bounce 0 the albedo, normal and depth sums; the light pdf
    of hit emitters (after bounce 0, when an emissive geom is sampled); the light of escaping rays (with an
    environment or a sun); the emission step; then, before the last bounce, the light uniforms, the light
    sample, the shadow test, the shadow ray through the same intersection and cutout rounds, the visibility
    test, the surface evaluation toward the light and the direct-light step (kept only on lanes with a hit); the
    surface uniforms, the surface sample and the advance step. After the bounces the film accumulates the path
    radiance. After the last sample the film is resolved on the device. The host then runs ``host.finish`` on
    the downloaded images (the pass resolve, temporal blending, denoising, tone mapping and sRGB, with the
    stage kernels of ``render`` where they have one).

    What stays on the device for the whole call: the rays and the path state (origin, direction, throughput,
    radiance, scattering pdf, delta flag, alive mask), the hit, surface, light sample and surface sample
    records, the random numbers, the film and AOV sums and the geom ids of the first hits.

    What is uploaded: once per call the pixel table (column, row, camera per lane), the lane mask, the random
    keys (seed, environment id) and counters (pixel, every bounce, every draw block), the camera poses, the
    primitive and mesh pose tables, the light frames, the packed textures, the ``MISS`` ray limits, a zero lane,
    a zero film and zero AOV sums. Per sample only the sample counter, 4 bytes per lane. What is downloaded: once
    per call, after the last launch, the resolved film, the AOV sums (when an output or the denoiser needs them)
    and the first-hit geom ids of sample 0 (when ``segmentation`` or temporal blending needs them).

    The image is the image of ``render`` with ``resident=False``: the same random numbers, the same stage
    kernels, a camera kernel and a fused intersection that agree with the camera lens and intersection kernels
    to float32 rounding. A path that leaves the scene before the last bounce keeps the light it found (the
    direct-light step only changes lanes with a hit).

    Raises ValueError for scenes with more than ``pathtrace_wavefront.static.RESIDENT_TILES`` mesh instance
    tiles, ``conv.CapacityError`` when the textures or the environment table do not fit in SBUF even with
    ``G = 1`` (render with ``resident=False`` then), and the errors of ``render`` for wrong arguments.
    """
    scene = _scene.scene(m, settings)
    settings = scene.settings
    width, height = _scene.resolution(m)
    poses = tuple(_float32(name, value) for name, value in (
        ('geom_xpos', geom_xpos), ('geom_xmat', geom_xmat), ('cam_xpos', cam_xpos), ('cam_xmat', cam_xmat),
        ('light_xpos', light_xpos), ('light_xdir', light_xdir)))
    _, nenv, poses = _poses(m, *poses)
    env = _environments(env, nenv)
    first_sample = _first_sample(first_sample)
    ncam = int(m.ncam)
    if not nenv:
        return _empty(settings, (0, ncam, height, width))

    plan = _plan(scene)
    count = ncam * height * width
    builders = _builders(scene, plan)
    G = Residency.fit(builders.values(), largest=_largest(nenv * -(-count // LANES)))
    kernels = {stage: build(G) for stage, build in builders.items()}
    lanes = Lanes(nenv, count, G)
    residency = Residency()
    _upload(residency, lanes, m, scene, plan, env, poses)
    loop = _Loop(residency, kernels, plan)
    for index in range(plan.spp):
        word = (first_sample + index) & _WORD
        residency.put('sample', _words(lanes, np.full((nenv, count), word, np.uint32)))
        loop.sample(first=index == 0)
    loop.run('resolve', {'total': 'film'}, {'linear': 'linear'})

    linear = lanes.unpack(residency.get('linear'), 3)
    aov = lanes.unpack(residency.get('aov'), AOV_WIDTH) if plan.aov else None
    segmentation = None
    if plan.segmentation:
        segmentation = np.rint(lanes.unpack(residency.get('segmentation'))).astype(np.int32)
    residency.drop()
    stages = _STAGES._replace(resolve=_resolved)
    return finish(stages, m, settings, linear, plan.spp, aov, segmentation, poses[2], poses[3], history)


# The resident loop: plan, kernels, uploads and the schedule of launches.

_WORD = 2**32 - 1
# Most groups of 128 lanes per launch the resident loop asks the stage kernels for.
_LARGEST_G = 8
# Hit fields of the fused intersection, in its output order, and its per-environment pose tables.
_HIT = ('t', 'geomid', 'normal', 'shading', 'uv', 'tangent')
_POSE_TABLES = ('prim_xpos', 'prim_xmat', 'mesh_xpos', 'mesh_xmat')
# Path state the advance step replaces (written to '<name>_next', then swapped in); 'alive' is handled apart.
_STATE = ('throughput', 'origin', 'direction', 'pdf', 'delta')
_CUT = ('cut_origin', 'cut_t_max', 'cut_travelled')
_LANE_KERNELS = {}


class _Plan(NamedTuple):
    """The stages one resident render runs, fixed for the call by its scene and settings.

    spp, bounces, jitter, rr_depth  the settings of the same names.
    sample_lights  light sampling is on and the scene has a light.
    geom_lights    ``sample_lights`` and some geom is a sampled emitter: hits need their light pdf.
    miss_lights    the scene has an environment or a sun: escaping rays get ``light_miss`` radiance.
    layers         cutout re-traces per ray (``cutout_layers``; 0 without cutout geoms).
    aov            the albedo, normal and depth sums are needed (``host._needs``).
    segmentation   the first-hit geom ids of sample 0 are needed (``host._needs``).
    """

    spp: int
    bounces: int
    jitter: bool
    rr_depth: int
    sample_lights: bool
    geom_lights: bool
    miss_lights: bool
    layers: int
    aov: bool
    segmentation: bool


def _plan(scene):
    """The ``_Plan`` of a resident render of ``scene`` (its settings included)."""
    settings = scene.settings
    sample_lights = bool(settings.light_sampling) and len(scene.lights.kind) > 0
    aov, segmentation = _needs(settings)
    cutouts = bool(np.asarray(scene.cutout, dtype=bool).any())
    return _Plan(spp=int(settings.spp), bounces=int(settings.bounces), jitter=bool(settings.jitter),
                 rr_depth=int(settings.rr_depth), sample_lights=sample_lights,
                 geom_lights=sample_lights and bool(np.any(np.asarray(scene.lights.geom_light) >= 0)),
                 miss_lights=bool(_miss_lights(scene)), layers=int(settings.cutout_layers) if cutouts else 0,
                 aov=bool(aov), segmentation=bool(segmentation))


def _largest(tiles):
    """The smallest power of two ``G >= tiles``, at most ``_LARGEST_G``: no launch holds only padding groups."""
    G = 1
    while G < tiles and G < _LARGEST_G:
        G *= 2
    return G


def _miss_stage(camera):
    """The stage name of the ``light_miss`` kernel for camera rays (``camera``) or bounce rays."""
    return 'miss_camera' if camera else 'miss_bounce'


def _resolved(total, count, exposure):
    """The ``resolve`` stage of ``host.finish`` for a film the device has already resolved: ``total`` as it is."""
    return total


def _builders(scene, plan):
    """``{stage: G -> kernel}`` for every kernel a resident render of ``scene`` launches, all with the same ``G``.

    The stage kernels are the ones the stage-by-stage ``render`` uses (random numbers, surface, light sample,
    light pdf, light of escaping rays, surface scattering, integrator steps, film), plus the camera, hit, shadow,
    visibility, cutout step and merge kernels and the fused intersection of ``pathtrace_wavefront`` and the two
    lane kernels of ``_lane_kernel``. Only the kernels ``plan`` needs are listed.
    """
    settings = scene.settings
    emission = {'mis': settings.light_sampling, 'clamp': settings.clamp,
                'background': 'input' if plan.miss_lights else settings.background}
    builders = {
        'random': _random.build,
        'camera': lambda G: _wavefront.build('camera', scene, G),
        'intersect': lambda G: _wavefront.build('intersect', scene, G),
        'hit': lambda G: _wavefront.build('hit', None, G),
        'surface': lambda G: _surface.build(scene, G),
        'emission': lambda G: _integrate.build('emission', G, **emission),
        'accumulate': lambda G: _film.build('accumulate', G),
        'resolve': lambda G: _film.build('resolve', G, count=plan.spp, exposure=settings.exposure),
    }
    if plan.aov:
        builders['aov'] = lambda G: _film.build('aov', G)
    if plan.layers:
        builders['cutout'] = lambda G: _surface.build_cutout(scene, G)
        builders['cutout_step'] = lambda G: _wavefront.build('cutout', scene, G)
        builders['merge'] = lambda G: _wavefront.build('merge', None, G)
    if plan.miss_lights:
        for camera in ((True, False) if plan.bounces else (True,)):
            builders[_miss_stage(camera)] = (lambda G, camera=camera: _light_sample.build_miss(
                scene, G, mis=settings.light_sampling, camera=camera, background=settings.background))
    if not plan.bounces:
        return builders
    builders['bsdf_sample'] = lambda G: _bsdf.build('sample', G)
    for bounce in range(plan.bounces):
        builders[f'advance_{bounce}'] = (lambda G, bounce=bounce: _integrate.build(
            'advance', G, rr_depth=settings.rr_depth, epsilon=scene.epsilon, bounce=bounce))
    if plan.bounces > plan.rr_depth:
        builders['roulette'] = lambda G: _lane_kernel('roulette', G)
    if plan.sample_lights:
        builders.update({
            'light_sample': lambda G: _light_sample.build(scene, G),
            'shadow': lambda G: _wavefront.build('shadow', None, G),
            'visible': lambda G: _wavefront.build('visible', None, G),
            'bsdf_evaluate': lambda G: _bsdf.build('evaluate', G),
            'direct': lambda G: _integrate.build('direct', G, mis=True, clamp=settings.clamp),
            'keep': lambda G: _lane_kernel('keep', G),
        })
        if plan.geom_lights:
            builders['light_pdf'] = lambda G: _light_sample.build_pdf(scene, G)
    return builders


def _words(lanes, values):
    """uint32 values ``(nenv, count)`` laid out in lanes as the int32 bit patterns the random kernel takes."""
    return lanes.pack(np.ascontiguousarray(values, dtype=np.uint32).view(np.int32), dtype=np.int32)


def _constant(lanes, value, width=1):
    """A buffer of ``width`` float32 values per lane, all ``value`` (padding lanes included)."""
    return np.full((lanes.batches, LANES, lanes.G, 1, width), value, np.float32)


def _pixel_table(ncam, width, height):
    """``(column, row, camera)`` of every pixel ``camera * H * W + row * W + column``, ``(ncam H W, 3)`` float32."""
    index = np.arange(ncam * height * width)
    return np.stack((index % width, (index // width) % height, index // (width * height)), axis=-1).astype(
        np.float32)


def _upload(residency, lanes, m, scene, plan, env, poses):
    """Put every buffer the loop reads but never writes, and the zero film and AOV sums: the uploads of one call.

    Per-lane values are laid out by ``Lanes.pack``; per-environment tables by ``Lanes.tables`` from the layout
    each kernel's own packer makes (``pathtrace_wavefront.kernel.pose_tables``, the ``(3, N)`` and ``(9, N)``
    light tables of ``pathtrace_light_sample.kernel``); the packed texture row of ``pathtrace_surface.kernel`` is
    copied into every lane.
    """
    settings = scene.settings
    geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir = poses
    nenv, count, ncam = lanes.nenv, lanes.count, int(m.ncam)
    width, height = _scene.resolution(m)
    put = residency.put
    put('pixel', lanes.pack(np.broadcast_to(_pixel_table(ncam, width, height), (nenv, count, 3))))
    put('valid', lanes.valid())
    put('key0', _words(lanes, np.full((nenv, count), settings.seed, np.uint32)))
    put('key1', _words(lanes, np.broadcast_to(env[:, None], (nenv, count))))
    put('pixel_index', _words(lanes, np.broadcast_to(np.arange(count, dtype=np.uint32), (nenv, count))))
    for bounce in range(max(plan.bounces, 1)):
        put(f'bounce_{bounce}', _words(lanes, np.full((nenv, count), bounce, np.uint32)))
    blocks = [BLOCK_CAMERA] if plan.jitter else []
    if plan.bounces:
        blocks += [BLOCK_LIGHT, BLOCK_BSDF] if plan.sample_lights else [BLOCK_BSDF]
    for block in blocks:
        put(f'block_{block}', _words(lanes, np.full((nenv, count), block, np.uint32)))
    put('cam_xpos', lanes.tables(cam_xpos))
    put('cam_xmat', lanes.tables(cam_xmat.reshape(nenv, ncam, 9)))
    for name, table in _wavefront.pose_tables(scene, geom_xpos, geom_xmat).items():
        put(name, lanes.tables(table))
    if plan.sample_lights or plan.miss_lights:
        light_pos, light_axes = _scene.light_frames(scene, geom_xpos, geom_xmat, light_xpos, light_xdir)
        pos_table, axes_table = _light_sample._tables(np.asarray(light_pos, np.float32),
                                                      np.asarray(light_axes, np.float32))
        put('light_pos', lanes.tables(pos_table))
        put('light_axes', lanes.tables(axes_table))
    row = _surface.textures(scene)
    put('textures', np.broadcast_to(row, (lanes.batches, LANES, lanes.G, 1, row.shape[1])))
    put('miss', _constant(lanes, MISS))
    put('zero', _constant(lanes, 0.))
    if not plan.jitter:
        # The camera kernel reads u only to jitter; without jitter any four values do.
        put('draws', _constant(lanes, 0., 4))
    put('film', _constant(lanes, 0., 3))
    if plan.aov:
        put('aov', _constant(lanes, 0., AOV_WIDTH))
    if plan.segmentation:
        put('segmentation', _constant(lanes, -1.))


class _Loop:
    """The launches of one resident render: buffers in ``residency``, kernels by stage name, schedule ``plan``.

    Buffer names are fixed: the path state (``origin``, ``direction``, ``throughput``, ``radiance``, ``pdf``,
    ``delta``, ``alive``; ``path_valid`` the lanes whose camera ray exists), the hit (``hit_*``) and shadow ray
    (``blocker_*``) records, the hit setup (``position``, ``found``, ``wo``, ``depth``), the surface (``material``,
    ``emitted``, ``light``, ``shading``, ``albedo``), the light sample (``sampled_*``), the random numbers
    (``draws``) and the sums (``film``, ``aov``). A kernel never writes a buffer it reads: a new value of ``name``
    is written to ``name + '_next'`` and swapped in, which moves no data.
    """

    def __init__(self, residency, kernels, plan):
        self.residency, self.kernels, self.plan = residency, kernels, plan

    def run(self, stage, inputs, outputs):
        """Launch the kernel of ``stage`` on every launch tile (``Residency.run``)."""
        self.residency.run(self.kernels[stage], inputs, outputs)

    def replace(self, stage, inputs, port, name):
        """Launch ``stage`` with its output ``port`` written to ``name + '_next'``, then swap that into ``name``."""
        self.run(stage, inputs, {port: name + '_next'})
        self.residency.swap(name, name + '_next')

    def random(self, bounce, block):
        """The four uniforms of ``(seed, env, pixel, sample, bounce, block)`` of every lane into ``draws``."""
        self.run('random', {'key0': 'key0', 'key1': 'key1', 'c0': 'pixel_index', 'c1': 'sample',
                            'c2': f'bounce_{bounce}', 'c3': f'block_{block}'}, {'unit': 'draws'})

    def nearest(self, prefix, origin, direction, t_max, valid):
        """The nearest surface no alpha cutout lets the rays pass, into the buffers ``prefix + _HIT``.

        The fused intersection, then (with cutout geoms) ``layers`` rounds of: the cutout test of the current
        hit, the step of cut rays to just past it, the re-trace of the cut rays with the remaining limit and the
        merge of their new hits (``t`` from the original origin, ``MISS`` stays ``MISS``). Rounds run whether or
        not a lane is cut: an uncut hit stays uncut, so a round changes nothing on it. The same rules as
        ``host.nearest``.
        """
        tables = {name: name for name in _POSE_TABLES}
        hit = {field: prefix + field for field in _HIT}
        again = {field + '_new': prefix + field + '_new' for field in _HIT}
        self.run('intersect', {**tables, 'origin': origin, 'direction': direction, 't_max': t_max, 'valid': valid},
                 hit)
        for layer in range(self.plan.layers):
            first = layer == 0
            self.run('cutout', {'geomid': hit['geomid'], 'uv': hit['uv'], 'textures': 'textures'}, {'cut': 'cut'})
            # The step from the latest origin: the first hit, then the latest re-trace.
            step = hit['t'] if first else again['t_new']
            sources = (origin, t_max, 'zero') if first else _CUT
            targets = _CUT if first else tuple(name + '_next' for name in _CUT)
            self.run('cutout_step', {'origin': sources[0], 'direction': direction, 't': step, 't_max': sources[1],
                                     'travelled': sources[2], 'cut': 'cut'},
                     dict(zip(('origin_out', 't_max_out', 'travelled_out'), targets, strict=True)))
            if not first:
                for name in _CUT:
                    self.residency.swap(name, name + '_next')
            self.run('intersect', {**tables, 'origin': 'cut_origin', 'direction': direction, 't_max': 'cut_t_max',
                                   'valid': 'cut'}, {field: again[field + '_new'] for field in _HIT})
            self.run('merge', {'cut': 'cut', **hit, 'travelled': 'cut_travelled', **again},
                     {field + '_out': hit[field] + '_next' for field in _HIT})
            for field in _HIT:
                self.residency.swap(hit[field], hit[field] + '_next')

    def sample(self, first):
        """One sample pass: camera rays, every bounce, and the path radiance added to the film.

        ``first`` marks sample 0, whose first-hit geom ids are kept for the ``segmentation`` output.
        """
        plan = self.plan
        if plan.jitter:
            self.random(0, BLOCK_CAMERA)
        self.run('camera', {'pixel': 'pixel', 'valid': 'valid', 'u': 'draws', 'cam_xpos': 'cam_xpos',
                            'cam_xmat': 'cam_xmat'},
                 {'origin': 'origin', 'direction': 'direction', 'alive': 'path_valid', 'throughput': 'throughput',
                  'radiance': 'radiance', 'pdf': 'pdf', 'delta': 'delta', 'forward': 'forward'})
        alive = 'path_valid'
        for bounce in range(plan.bounces + 1):
            self.shade(bounce, alive, first)
            if bounce == plan.bounces:
                break
            if plan.sample_lights:
                self.direct(bounce)
            alive = self.advance(bounce, alive)
        self.replace('accumulate', {'total': 'film', 'value': 'radiance', 'valid': 'path_valid'}, 'total', 'film')

    def shade(self, bounce, alive, first):
        """Trace the path rays of ``bounce``, look up their surfaces and add what they see to the radiance.

        The emission step runs on every lane that has a camera ray (``path_valid``), not only the live ones: an
        ended path has throughput 0 and no hit, so it adds exactly 0 and keeps its radiance.
        """
        plan = self.plan
        self.nearest('hit_', 'origin', 'direction', 'miss', alive)
        self.run('hit', {'origin': 'origin', 'direction': 'direction', 't': 'hit_t', 'geomid': 'hit_geomid',
                         'alive': alive, 'forward': 'forward'},
                 {'position': 'position', 'found': 'found', 'wo': 'wo', 'depth': 'depth'})
        self.run('surface', {'geomid': 'hit_geomid', 'uv': 'hit_uv', 'normal': 'hit_normal',
                             'shading': 'hit_shading', 'tangent': 'hit_tangent', 'wo': 'wo', 'textures': 'textures'},
                 {'material': 'material', 'emitted': 'emitted', 'light': 'light', 'shading_out': 'shading',
                  'albedo': 'albedo'})
        if bounce == 0 and plan.aov:
            self.replace('aov', {'total': 'aov', 'albedo': 'albedo', 'normal': 'shading', 'depth': 'depth',
                                 'hit': 'found'}, 'out_total', 'aov')
        if bounce == 0 and first and plan.segmentation:
            # Sample 0's first-hit ids move to 'segmentation', which no kernel writes; no data moves.
            self.residency.swap('hit_geomid', 'segmentation')
        light_pdf = 'zero'
        if bounce > 0 and plan.geom_lights:
            self.run('light_pdf', {'light_pos': 'light_pos', 'light_axes': 'light_axes', 'origin': 'origin',
                                   'position': 'position', 'normal': 'hit_normal', 'light': 'light'},
                     {'pdf': 'hit_light_pdf'})
            light_pdf = 'hit_light_pdf'
        inputs = {'throughput': 'throughput', 'radiance': 'radiance', 'hit': 'found', 'emitted': 'emitted',
                  'bsdf_pdf': 'pdf', 'delta': 'delta', 'light_pdf': light_pdf, 'valid': 'path_valid'}
        if plan.miss_lights:
            self.run(_miss_stage(bounce == 0), {'light_pos': 'light_pos', 'light_axes': 'light_axes',
                                                'direction': 'direction', 'bsdf_pdf': 'pdf', 'delta': 'delta'},
                     {'radiance': 'miss_radiance'})
            inputs['background'] = 'miss_radiance'
        self.replace('emission', inputs, 'radiance', 'radiance')

    def direct(self, bounce):
        """Sample one light per hit, trace its shadow ray and add the direct light on the lanes with a hit.

        The direct-light step zeroes the lanes it does not shade, so ``keep`` puts back the radiance of every
        lane without a hit (paths that left the scene keep the light they found).
        """
        self.random(bounce, BLOCK_LIGHT)
        self.run('light_sample', {'light_pos': 'light_pos', 'light_axes': 'light_axes', 'position': 'position',
                                  'normal': 'hit_normal', 'u': 'draws'},
                 {port: 'sampled_' + port for port in _LIGHT_SAMPLE.writes})
        self.run('shadow', {'found': 'found', 'castshadow': 'sampled_castshadow', 'pdf': 'sampled_pdf'},
                 {'shadow': 'shadow'})
        self.nearest('blocker_', 'sampled_origin', 'sampled_direction', 'sampled_distance', 'shadow')
        self.run('visible', {'t': 'blocker_t', 'distance': 'sampled_distance', 'castshadow': 'sampled_castshadow'},
                 {'unoccluded': 'unoccluded'})
        self.run('bsdf_evaluate', {'material': 'material', 'normal': 'shading', 'wo': 'wo',
                                   'wi': 'sampled_direction'}, {'value': 'bsdf_value', 'pdf': 'bsdf_pdf'})
        self.run('direct', {'throughput': 'throughput', 'radiance': 'radiance', 'unoccluded': 'unoccluded',
                            'light_radiance': 'sampled_radiance', 'light_pdf': 'sampled_pdf',
                            'light_delta': 'sampled_delta', 'bsdf_value': 'bsdf_value', 'bsdf_pdf': 'bsdf_pdf',
                            'valid': 'found'}, {'radiance': 'lit'})
        self.replace('keep', {'mask': 'found', 'value': 'lit', 'previous': 'radiance'}, 'kept', 'radiance')

    def advance(self, bounce, alive):
        """Sample the surface scattering of every hit and move the paths to their next ray; returns the name of
        the alive mask for the next bounce."""
        self.random(bounce, BLOCK_BSDF)
        rr = 'zero'  # the advance kernel reads rr only from bounce rr_depth on
        if bounce >= self.plan.rr_depth:
            self.run('roulette', {'draws': 'draws'}, {'rr': 'rr'})
            rr = 'rr'
        self.run('bsdf_sample', {'material': 'material', 'normal': 'shading', 'wo': 'wo', 'u': 'draws'},
                 {'wi': 'wi', 'weight': 'weight', 'pdf': 'scatter_pdf', 'delta': 'scatter_delta'})
        target = 'alive' if alive == 'path_valid' else 'alive_next'
        self.run(f'advance_{bounce}',
                 {'throughput': 'throughput', 'position': 'position', 'normal': 'hit_normal', 'wi': 'wi',
                  'weight': 'weight', 'pdf': 'scatter_pdf', 'delta': 'scatter_delta', 'hit': 'found', 'rr': rr,
                  'valid': alive},
                 {**{name: name + '_next' for name in _STATE}, 'alive': target})
        for name in _STATE:
            self.residency.swap(name, name + '_next')
        if target == 'alive_next':
            self.residency.swap('alive', 'alive_next')
        return 'alive'


# Lane kernels of the resident loop.


def _lane_run(shapes, dtypes, ops, sources, target, arguments):
    """Kernel body of the lane kernels: DMA the inputs into their SBUF slots, run the ops, DMA the output."""
    slots = [nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, dtypes, strict=True)]
    for slot, argument in zip(sources, arguments, strict=True):
        nisa.dma_copy(dst=slots[slot], src=argument)
    conv.execute_ops(slots, ops)
    result = nl.ndarray(shapes[target], dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=result, src=slots[target])
    return result


def _build_lane_kernel(kind, G):
    cx = conv.Context(G)
    if kind == 'keep':
        reads, writes = ('mask', 'value', 'previous'), ('kept',)
        mask, value, previous = cx.temp(1, 1), cx.temp(1, 3), cx.temp(1, 3)
        kept, chosen = cx.temp(1, 3), cx.temp(1, 1)
        cx.issue('ge', chosen, mask, 0.5)
        cx.issue('copy', kept, previous)
        for axis in range(3):
            cx.issue('copy_if', kept.cols(axis), value.cols(axis), chosen)
        inputs, output = (mask, value, previous), kept
    else:
        reads, writes = ('draws',), ('rr',)
        draws, rr = cx.temp(1, 4), cx.temp(1, 1)
        cx.issue('copy', rr, draws.cols(3))
        inputs, output = (draws,), rr
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    sources, target = tuple(tile.slot for tile in inputs), output.slot
    cx.instructions['DMA'] += len(inputs) + 1

    if kind == 'keep':
        @nki.jit
        def keep_kernel(mask, value, previous):
            return _lane_run(shapes, dtypes, ops, sources, target, (mask, value, previous))

        function = keep_kernel
    else:
        @nki.jit
        def roulette_kernel(draws):
            return _lane_run(shapes, dtypes, ops, sources, target, (draws,))

        function = roulette_kernel
    return conv.Kernel(f'pathtrace_{kind}', reads, writes, G, cx.instructions, cx.slot_bytes, function,
                       tuple(shapes[slot] for slot in sources), (np.float32,) * len(sources))


def _lane_kernel(kind, G):
    """A lane kernel of the resident loop for ``G`` groups of 128 lanes, built once per ``(kind, G)``.

    ``'keep'``: ports ``mask (1, 1)`` (0/1), ``value (1, 3)``, ``previous (1, 3)``; writes ``kept (1, 3)``,
    ``value`` where ``mask`` holds, ``previous`` elsewhere (a predicated copy). ``'roulette'``: port ``draws
    (1, 4)`` (the ``BLOCK_BSDF`` uniforms); writes ``rr (1, 1)``, their column 3 (the Russian roulette uniform).
    Plain ``runtime.conv`` ops on the Vector engine.
    """
    if kind not in ('keep', 'roulette'):
        raise ValueError(f"pathtrace: lane kernel kind must be 'keep' or 'roulette', got {kind!r}")
    if (kind, G) not in _LANE_KERNELS:
        _LANE_KERNELS[kind, G] = _build_lane_kernel(kind, G)
    return _LANE_KERNELS[kind, G]
