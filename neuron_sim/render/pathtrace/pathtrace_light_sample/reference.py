# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/light/sample.h, intern/cycles/kernel/light/point.h,
#   intern/cycles/kernel/light/spot.h, intern/cycles/kernel/light/area.h, intern/cycles/kernel/light/distant.h.
# Changes: NumPy forms batched over rays and environments; uniform light choice; spheres sampled by the cone of
#   directions they subtend; rectangles one-sided and sampled uniformly by area; boxes sampled by area-proportional
#   face choice; MuJoCo spot attenuation (cosine power); a fixed-epsilon shadow-ray offset; suns (distant.h)
#   sampled uniformly over their cone with 1 - cos in a cancellation-free form; the environment sampled through
#   its importance table; light of escaping rays (suns, environment) with the power heuristic.
"""Next-event light samples and the light pdf of a hit, in NumPy (device "reference", on the host).

The light list of a scene (``Scene.lights``) holds the active model lights and the lights fixed in the world
(point, spot, directional, sun), the emissive sphere, rectangle (finite plane) and box geoms without an emission
texture or alpha cutout, and the environment (last, when there is one). ``light_sample`` picks one light per ray
uniformly with the first uniform, ``i = min(floor(u0 N), N - 1)`` with probability ``pmf = 1 / N``, and samples
it:

- point and spot lights: the light position; radiance ``color / r^2``; a spot is zero outside its cutoff cone and
  is scaled by ``cos^exponent`` of the angle to its axis inside it;
- directional lights: the direction against the light's axis; radiance ``color``;
- spheres: a uniform direction inside the cone the sphere subtends, up to the near surface of the sphere;
- rectangles: a uniform point on the rectangle, seen only from its emitting (+z) side;
- boxes: a face chosen with probability proportional to its area (fourth uniform), then a uniform point on it,
  seen only from outside;
- suns: a uniform direction inside the cone of half angle ``h`` about the direction against the sun's axis
  (``cos h = Lights.cos_angle``); radiance ``color / (2 pi (1 - cos h))``, so the whole disc gives the irradiance
  ``color`` at normal incidence (up to the cosine over the disc); ``1 - cos h`` is evaluated as
  ``sin^2 h / (1 + cos h)``, which keeps its precision for the tiny cones of real suns;
- the environment: a direction drawn from its importance table (``pathtrace_environment``) with the second and
  third uniforms, in the environment frame held by the light's axes; radiance the environment's.

Point, spot and directional samples are delta samples (``delta`` True): their ``pdf`` is the choice probability
alone. Area, sun and environment samples carry the solid-angle pdf at the shading point including the choice
probability. A sample that cannot contribute (a spot outside its cone, a shading point inside a sphere, the back of
a rectangle or of a box face, a light at the shading point, a zero-density environment direction) has radiance 0
and pdf 0. The shadow ray starts at the shading point moved off the surface by ``scene.epsilon`` toward the light;
its length is the distance to the light point less twice that offset (never negative), ``MISS`` for directional
lights, suns and the environment. For spheres, rectangles and boxes that distance is measured along the shadow ray
from its origin to the light surface (for a ray that passes a sphere, to its closest approach).

``light_pdf`` gives the solid-angle pdf with which ``light_sample`` would have produced a point on an emissive
geom that a ray hit: the multiple importance sampling weight of an emitter found by surface scattering.
``light_miss`` gives the light a ray brings back when it leaves the scene: the environment (or the background)
plus every sun whose cone holds the ray, each weighted by the power heuristic against light sampling unless the
ray came from a delta lobe.

Arrays are batched over ``(nenv, nray)``. Inputs may be float32 or float64; results have the floating dtype of the
geometric inputs. Invalid lanes give zeros, ``MISS`` distances and False flags. The kernel role computes the same
results with NKI kernels for the "simulator" and "trainium" devices.
"""

from math import pi

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_environment import reference as _environment
from neuron_sim.render.pathtrace.pathtrace_light_sample.static import LightSample
from neuron_sim.render.pathtrace.pathtrace_math.reference import (
    dot, offset_origin, power_heuristic, sincos_turn, to_world, uniform_cone,
)
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    BOX, DIRECTIONAL, ENVIRONMENT, MISS, POINT, RECT, SPHERE, SPOT, SUN,
)

# Rows of the per-light constant table shared by the reference and the kernel (one column per light).
# rows 0..7: one-hot of the light kind, row index = kind code
_COLOR = 8                      # rows 8..10: colour (intensity, irradiance or radiance)
_SIZE = 11                      # rows 11..13: sphere radius / rectangle half sizes / box half sizes
_INV_AREA = 14                  # 1 / area for rectangles and boxes, 0 otherwise
_COS_CUTOFF = 15                # cosine of the spot cutoff
_EXPONENT = 16                  # spot attenuation exponent
_CASTSHADOW = 17                # 1 when the light is shadowed
_FACES = 18                     # rows 18..22: cumulative face probabilities (+x, -x, +y, -y, +z); rectangle: +z
_TWO_SIDED = 23                 # 1 for boxes: light_pdf uses |cos| at the hit
_COS_ANGLE = 24                 # cosine of the half angle of a sun's cone, 1 otherwise
_ONE_MINUS = 25                 # 1 - cos of a sun's half angle (cancellation-free), 0 otherwise
_ROWS = 26
_RECT_FACES = (0., 0., 0., 0., 2.)  # every u3 in [0, 1) picks face 4 (+z), so a rectangle is a flat +z box face
_TINY = 1e-30                   # floor of the spot cosine before its logarithm


def _count(scene):
    """Number of lights N of the scene; light sampling needs N >= 1."""
    count = len(scene.lights.kind)
    if count < 1:
        raise ValueError('pathtrace: light sampling needs at least one light (N >= 1); skip it when the scene '
                         'has none')
    return count


def _one_minus_cos(cos_angle):
    """``1 - cos h`` for cosines ``cos_angle`` of half angles in [0, pi / 2], as ``sin^2 h / (1 + cos h)``.

    The direct difference loses most digits for the half angle of a real sun (a quarter degree), the quotient
    keeps them: ``h`` is recovered with ``arccos`` in float64.
    """
    cos_angle = np.clip(np.asarray(cos_angle, dtype=np.float64), -1., 1.)
    sine = np.sin(np.arccos(cos_angle))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(cos_angle > -1., sine * sine / np.maximum(1. + cos_angle, _TINY), 2.)


def _constants(scene):
    """The per-light constant table ``(_ROWS, N)`` float64, built from ``scene.lights``."""
    lights = scene.lights
    count = _count(scene)
    return _table(lights, count)


def _table(lights, count):
    """The per-light constant table of ``count`` lights (``count`` may be 0 for ``light_miss``)."""
    kind = np.asarray(lights.kind)
    size = np.asarray(lights.size, dtype=np.float64)
    area = np.asarray(lights.area, dtype=np.float64)
    table = np.zeros((_ROWS, count))
    table[kind, np.arange(count)] = 1.
    table[_COLOR:_COLOR + 3] = np.asarray(lights.color, dtype=np.float64).T
    table[_SIZE:_SIZE + 3] = size.T
    surface = (kind == RECT) | (kind == BOX)
    table[_INV_AREA] = np.where(surface & (area > 0), 1. / np.where(area > 0, area, 1.), 0.)
    table[_COS_CUTOFF] = np.asarray(lights.cos_cutoff, dtype=np.float64)
    table[_EXPONENT] = np.asarray(lights.exponent, dtype=np.float64)
    table[_CASTSHADOW] = np.asarray(lights.castshadow, dtype=bool)
    for light in np.flatnonzero(kind == RECT):
        table[_FACES:_FACES + 5, light] = _RECT_FACES
    for light in np.flatnonzero(kind == BOX):
        sx, sy, sz = size[light]
        faces = np.repeat([sy * sz, sz * sx, sx * sy], 2)
        total = faces.sum()
        table[_FACES:_FACES + 5, light] = np.cumsum(faces)[:5] / total if total > 0 else _RECT_FACES
    table[_TWO_SIDED] = kind == BOX
    sun = kind == SUN
    cos_angle = np.asarray(lights.cos_angle, dtype=np.float64)
    table[_COS_ANGLE] = np.where(sun, cos_angle, 1.)
    table[_ONE_MINUS] = np.where(sun, _one_minus_cos(cos_angle), 0.)
    return table


def _environment_light(scene):
    """Index of the environment in the light list, or None; checks that the scene holds its table."""
    index = np.flatnonzero(np.asarray(scene.lights.kind) == ENVIRONMENT)
    if not index.size:
        return None
    if index.size > 1 or getattr(scene, 'environment', None) is None:
        raise ValueError('pathtrace: the light list holds an environment light but the scene has no single '
                         'environment table')
    return int(index[0])


def _environment_table(scene, light_axes, env, light):
    """The scene's environment table with the frame of environment ``env`` (``light_axes[env, light]``)."""
    return scene.environment._replace(axes=np.asarray(light_axes[env, light], dtype=np.float64))


def _unit_or_up(v):
    """``v`` where ``v . v > 0`` (so not zero and not NaN), else +z: a direction every table lookup can take.

    The kernels apply the same rule (``kernel._unit_or_up``) before the environment and sun terms of ``light_miss``.
    """
    usable = np.einsum('...i,...i', v, v) > 0
    return np.where(usable[..., None], v, np.asarray([0., 0., 1.], dtype=v.dtype))


def _sun_unit(one_minus):
    """``(1 / (2 pi one_minus) where one_minus > 0 else 0, mask one_minus > 0)``: the cone's uniform density."""
    usable = one_minus > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(usable, (1. / (2. * pi)) / _safe(usable, one_minus), 0.), usable


def _sun_cone(u1, u2, one_minus):
    """Uniform direction about +z inside the cone ``1 - z <= one_minus``, without cancellation.

    ``t = u1 one_minus`` is ``1 - z``; ``1 - z^2 = t (2 - t)``. Same mapping as ``uniform_cone``.
    """
    t = u1 * one_minus
    r = np.sqrt(np.maximum(t * (2. - t), 0.))
    s, c = sincos_turn(u2)
    return np.stack([r * c, r * s, 1. - t], axis=-1)


def _floating(name, value):
    array = np.asarray(value)
    if array.dtype not in (np.float32, np.float64):
        raise TypeError(f'pathtrace: {name} must be float32 or float64, got {array.dtype}')
    return array


def _inputs(scene, light_pos, light_axes, rays, valid, empty=False):
    """Check the light frames, the per-ray arrays and the lane mask; return them in shape.

    ``rays`` is a sequence of ``(name, array, width)``. Returns ``(dtype, light_pos, light_axes, arrays, valid)``
    where ``dtype`` is the result type of the frames and of every per-ray array except ``u``, the frames have shapes
    ``(nenv, N, 3)`` and ``(nenv, N, 3, 3)`` and each array ``(nenv, nray, width)``. ``empty`` accepts a scene
    without lights (N = 0).
    """
    count = len(scene.lights.kind) if empty else _count(scene)
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'pathtrace: valid must be boolean, got {valid.dtype}')
    if valid.ndim != 2:
        raise ValueError(f'pathtrace: valid must have shape (nenv, nray), got {valid.shape}')
    nenv, nray = valid.shape
    light_pos = _floating('light_pos', light_pos)
    if light_pos.shape != (nenv, count, 3):
        raise ValueError(f'pathtrace: light_pos must have shape ({nenv}, {count}, 3), got {light_pos.shape}')
    light_axes = _floating('light_axes', light_axes)
    if light_axes.shape not in ((nenv, count, 3, 3), (nenv, count, 9)):
        raise ValueError(f'pathtrace: light_axes must have shape ({nenv}, {count}, 3, 3), got {light_axes.shape}')
    light_axes = light_axes.reshape(nenv, count, 3, 3)
    arrays, kinds = [], [light_pos.dtype, light_axes.dtype]
    for name, value, width in rays:
        value = _floating(name, value)
        if value.shape != (nenv, nray, width):
            raise ValueError(f'pathtrace: {name} must have shape ({nenv}, {nray}, {width}), got {value.shape}')
        arrays.append(value)
        if name != 'u':
            kinds.append(value.dtype)
    return np.result_type(*kinds), light_pos, light_axes, arrays, valid


def _light_index(scene, light, valid):
    """Check the light indices of ``light_pdf``: integers in [-1, N - 1] on valid lanes."""
    count = _count(scene)
    light = np.asarray(light)
    if light.dtype == np.bool_ or light.dtype.kind not in 'iu':
        raise TypeError(f'pathtrace: light must hold integer light indices, got {light.dtype}')
    if light.shape != valid.shape:
        raise ValueError(f'pathtrace: light must have shape {valid.shape}, got {light.shape}')
    used = light[valid]
    if used.size and (used.min() < -1 or used.max() >= count):
        raise ValueError(f'pathtrace: light indices must lie in [-1, {count - 1}]')
    return np.where(valid, light, -1).astype(np.int64)


def _choice(u0, count):
    """Light index ``min(floor(u0 N), N - 1)``, computed in the dtype of ``u0`` (float32 like the kernel)."""
    scaled = u0 * u0.dtype.type(count)
    return np.clip(np.floor(scaled), 0, count - 1).astype(np.int64)


def _safe(mask, value):
    return np.where(mask, value, 1.)


def _inverse_length(r2):
    """``1 / sqrt(r2)`` where ``r2 > 0``, else 0; and the mask ``r2 > 0``."""
    positive = r2 > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        inverse = np.where(positive, 1. / np.sqrt(_safe(positive, r2)), 0.)
    return inverse, positive


def _cone(r2, radius2):
    """Cone of a sphere of squared radius ``radius2`` seen from squared distance ``r2`` to its centre.

    Returns ``(outside, cos_max, one_minus)``: ``outside`` when the point lies outside the sphere, the cosine of the
    cone half angle and ``1 - cos_max`` in the cancellation-free form ``s / (1 + cos_max)``, ``s = radius2 / r2``.
    """
    outside = r2 > radius2
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(outside, radius2 / _safe(outside, r2), 1.)
    cos_max = np.sqrt(np.maximum(1. - s, 0.))
    return outside, cos_max, s / (1. + cos_max)


def _sphere_pdf(pmf, outside, one_minus):
    positive = outside & (one_minus > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(positive, (pmf / (2. * pi)) / _safe(positive, one_minus), 0.), positive


def _surface_point(table, c, axes, u):
    """Uniform point on a rectangle or a chosen box face: ``(point, outward normal)`` in world space."""
    a, b = 2. * u[..., 1] - 1., 2. * u[..., 2] - 1.
    face = np.zeros(u.shape[:-1], dtype=np.int64)
    for k in range(5):
        face += u[..., 3] >= table[_FACES + k]
    axis = face // 2
    sign = np.where(face % 2 == 0, 1., -1.).astype(u.dtype)
    sx, sy, sz = table[_SIZE], table[_SIZE + 1], table[_SIZE + 2]
    q = np.stack([np.where(axis == 0, sign * sx, a * sx),
                  np.where(axis == 1, sign * sy, np.where(axis == 0, a * sy, b * sy)),
                  np.where(axis == 2, sign * sz, b * sz)], axis=-1)
    point = c + np.einsum('...ij,...j->...i', axes, q)
    column = np.take_along_axis(axes, np.broadcast_to(axis[..., None, None], (*axis.shape, 3, 1)), axis=-1)[..., 0]
    return point, sign[..., None] * column


def _environment_sample(scene, light_axes, u, mask):
    """Environment samples ``(direction, radiance, pdf)`` on the lanes of ``mask`` from the uniforms ``u[..., 1:3]``.

    Each environment's directions are turned into the world by the environment light's axes in ``light_axes``.
    Lanes outside ``mask`` are zero. Results have the dtype of ``u``.
    """
    direction = np.zeros((*mask.shape, 3), dtype=u.dtype)
    radiance = np.zeros((*mask.shape, 3), dtype=u.dtype)
    pdf = np.zeros(mask.shape, dtype=u.dtype)
    if not mask.any():
        return direction, radiance, pdf
    light = _environment_light(scene)
    for env in np.flatnonzero(mask.any(axis=1)):
        table = _environment_table(scene, light_axes, env, light)
        direction[env], radiance[env], pdf[env] = _environment.sample(table, u[env, :, 1:3], mask[env])
    return direction, radiance, pdf


def _finish(dtype, valid, origin, direction, distance, radiance, pdf, delta, castshadow):
    """Apply the invalid-lane rule (zeros, ``MISS``, False) and the dtype."""
    lane = valid[..., None]
    return LightSample(
        origin=np.where(lane, origin, 0.).astype(dtype),
        direction=np.where(lane, direction, 0.).astype(dtype),
        distance=np.where(valid, distance, MISS).astype(dtype),
        radiance=np.where(lane, radiance, 0.).astype(dtype),
        pdf=np.where(valid, pdf, 0.).astype(dtype),
        delta=valid & delta,
        castshadow=valid & castshadow,
    )


def light_sample(scene, light_pos, light_axes, position, normal, u, valid):
    """Sample one light per ray and return its shadow ray and contribution as a ``LightSample``.

    scene       the path tracing ``Scene`` (``pathtrace_scene.host.scene``); it must have at least one light.
    light_pos   (nenv, N, 3) light positions; light_axes (nenv, N, 3, 3) light frames (``host.light_frames``).
    position    (nenv, nray, 3) shading points; normal (nenv, nray, 3) their unit geometric normals.
    u           (nenv, nray, 4) the ``BLOCK_LIGHT`` uniforms: light choice, two position draws, box face.
    valid       (nenv, nray) bool lane mask.

    Raises ValueError when the scene has no light or a shape is wrong, TypeError for wrong dtypes.
    """
    count = _count(scene)
    dtype, light_pos, light_axes, (x, normal, u), valid = _inputs(
        scene, light_pos, light_axes, (('position', position, 3), ('normal', normal, 3), ('u', u, 4)), valid)
    nenv = valid.shape[0]
    choice = _choice(u[..., 0], count)
    u = u.astype(dtype)
    x = x.astype(dtype)
    normal = normal.astype(dtype)
    env = np.arange(nenv)[:, None]
    table = _constants(scene).astype(dtype)[:, choice]
    c = light_pos[env, choice].astype(dtype)
    axes = light_axes[env, choice].astype(dtype)
    z = axes[..., 2]
    pmf = 1. / count
    kind = {code: table[code] > 0.5 for code in (SPOT, DIRECTIONAL, POINT, SPHERE, RECT, BOX, SUN, ENVIRONMENT)}
    color = np.moveaxis(table[_COLOR:_COLOR + 3], 0, -1)

    # Point and spot lights, and the sphere cone: toward the light centre.
    d = c - x
    r2 = dot(d, d)
    inverse, near = _inverse_length(r2)
    toward = d * inverse[..., None]
    cos_a = -dot(toward, z)
    exponent = table[_EXPONENT]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore', under='ignore'):
        power = np.exp(exponent * np.log(np.maximum(cos_a, _TINY)))
    factor = np.where(cos_a > 0, power, np.where(exponent > 0, 0., 1.))
    factor = np.where(cos_a >= table[_COS_CUTOFF], factor, 0.)
    factor = np.where(kind[SPOT], factor, 1.)
    point_radiance = color * (factor * inverse * inverse)[..., None]
    point_ok = near & (factor > 0)

    # Spheres: a uniform direction in the subtended cone, up to the near surface.
    radius2 = table[_SIZE] * table[_SIZE]
    outside, cos_max, one_minus = _cone(r2, radius2)
    sphere_dir = to_world(uniform_cone(u[..., 1], u[..., 2], cos_max), toward)
    sphere_pdf, sphere_ok = _sphere_pdf(pmf, outside, one_minus)

    # Rectangles and boxes: a uniform point on the emitting surface.
    point, surface_normal = _surface_point(table, c, axes, u)
    e = point - x
    e2 = dot(e, e)
    surface_inverse, surface_near = _inverse_length(e2)
    surface_dir = e * surface_inverse[..., None]
    cos_l = -dot(surface_dir, surface_normal)
    surface_ok = surface_near & (cos_l > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        surface_pdf = np.where(surface_ok, pmf * table[_INV_AREA] * e2 / _safe(surface_ok, cos_l), 0.)

    # Suns: a uniform direction in the cone about the direction against the light's axis.
    sun_unit, sun_ok = _sun_unit(table[_ONE_MINUS])
    sun_dir = to_world(_sun_cone(u[..., 1], u[..., 2], table[_ONE_MINUS]), -z)

    # The environment: a direction from its importance table, in the frame of the light's axes.
    env_dir, env_radiance, env_pdf = _environment_sample(scene, light_axes, u, valid & kind[ENVIRONMENT])

    toward_light = kind[POINT] | kind[SPOT]
    surface = kind[RECT] | kind[BOX]
    distant = kind[DIRECTIONAL] | kind[SUN] | kind[ENVIRONMENT]
    direction = np.where(toward_light[..., None], toward, 0.)
    direction = np.where(kind[DIRECTIONAL][..., None], -z, direction)
    direction = np.where(kind[SPHERE][..., None], sphere_dir, direction)
    direction = np.where(surface[..., None], surface_dir, direction)
    direction = np.where(kind[SUN][..., None], sun_dir, direction)
    direction = np.where(kind[ENVIRONMENT][..., None], env_dir, direction)
    distance = np.where(toward_light, r2 * inverse, 0.)
    distance = np.where(surface, e2 * surface_inverse, distance)
    radiance = np.where(toward_light[..., None], point_radiance, color)
    radiance = np.where(kind[SUN][..., None], color * sun_unit[..., None], radiance)
    radiance = np.where(kind[ENVIRONMENT][..., None], color * env_radiance, radiance)
    pdf = np.where(toward_light | kind[DIRECTIONAL], pmf, 0.)
    pdf = np.where(kind[SPHERE], sphere_pdf, pdf)
    pdf = np.where(surface, surface_pdf, pdf)
    pdf = np.where(kind[SUN], pmf * sun_unit, pdf)
    pdf = np.where(kind[ENVIRONMENT], pmf * env_pdf, pdf)
    ok = np.where(toward_light, point_ok, kind[DIRECTIONAL])
    ok = np.where(kind[SPHERE], sphere_ok, ok)
    ok = np.where(surface, surface_ok, ok)
    ok = np.where(kind[SUN], sun_ok, ok)
    ok = np.where(kind[ENVIRONMENT], env_pdf > 0, ok)

    epsilon = scene.epsilon
    origin = offset_origin(x, normal, direction, dtype.type(epsilon))
    # Area lights: the length to the light surface along the shadow ray from its own origin. Measured from the
    # shading point it can overshoot the surface by much more than the 2 epsilon margin where the ray grazes a
    # sphere or meets a plane at a low angle, and the light then blocks its own sample.
    d_o = c - origin
    b_o = dot(sphere_dir, d_o)
    sphere_distance = b_o - np.sqrt(np.maximum(radius2 - (dot(d_o, d_o) - b_o * b_o), 0.))
    with np.errstate(divide='ignore', invalid='ignore'):
        plane_distance = dot(origin - point, surface_normal) / _safe(surface_ok, cos_l)
    distance = np.where(kind[SPHERE], sphere_distance, distance)
    distance = np.where(surface & surface_ok, plane_distance, distance)
    distance = np.where(distant, MISS, np.maximum(distance - 2. * epsilon, 0.))
    radiance = np.where(ok[..., None], radiance, 0.)
    pdf = np.where(ok, pdf, 0.)
    delta = kind[POINT] | kind[SPOT] | kind[DIRECTIONAL]
    castshadow = table[_CASTSHADOW] > 0.5
    return _finish(dtype, valid, origin, direction, distance, radiance, pdf, delta, castshadow)


def light_pdf(scene, light_pos, light_axes, origin, position, normal, light, valid):
    """Solid-angle pdf with which ``light_sample`` from ``origin`` picks ``position`` on light ``light``.

    origin      (nenv, nray, 3) the point the light is seen from (the previous path vertex).
    position    (nenv, nray, 3) the point hit on an emissive geom; normal (nenv, nray, 3) its unit outward
                geometric normal.
    light       (nenv, nray) int light index of the hit geom (``Lights.geom_light``), -1 for none.
    Other arguments as ``light_sample``. Returns pdf (nenv, nray), including the choice probability ``1 / N``:
    spheres ``pmf / (2 pi (1 - cos_max))`` with the cone seen from ``origin`` (0 from inside); rectangles
    ``pmf r^2 / (cos_l area)`` with ``cos_l`` the cosine at the hit toward ``origin``, 0 from behind; boxes the
    same with ``|cos_l|`` and the total area. 0 for point, spot and directional lights, for ``light = -1`` and on
    invalid lanes.
    """
    count = _count(scene)
    dtype, light_pos, light_axes, (origin, position, normal), valid = _inputs(
        scene, light_pos, light_axes,
        (('origin', origin, 3), ('position', position, 3), ('normal', normal, 3)), valid)
    light = _light_index(scene, light, valid)
    nenv = valid.shape[0]
    index = np.maximum(light, 0)
    env = np.arange(nenv)[:, None]
    table = _constants(scene).astype(dtype)[:, index]
    c = light_pos[env, index].astype(dtype)
    origin, position, normal = (value.astype(dtype) for value in (origin, position, normal))
    pmf = 1. / count

    d = c - origin
    r2 = dot(d, d)
    outside, _, one_minus = _cone(r2, table[_SIZE] * table[_SIZE])
    sphere_pdf, _ = _sphere_pdf(pmf, outside, one_minus)

    e = position - origin
    e2 = dot(e, e)
    inverse, near = _inverse_length(e2)
    cos_l = -dot(normal, e) * inverse
    cos_l = np.where(table[_TWO_SIDED] > 0.5, np.abs(cos_l), cos_l)
    surface_ok = near & (cos_l > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        surface_pdf = np.where(surface_ok, pmf * table[_INV_AREA] * e2 / _safe(surface_ok, cos_l), 0.)

    pdf = np.where(table[SPHERE] > 0.5, sphere_pdf, 0.)
    pdf = np.where((table[RECT] > 0.5) | (table[BOX] > 0.5), surface_pdf, pdf)
    return np.where(valid & (light >= 0), pdf, 0.).astype(dtype)


def _background(background):
    """The constant background of ``light_miss`` as three finite floats."""
    value = np.asarray(background, dtype=np.float64) if not isinstance(background, (str, bytes)) else None
    if value is None or value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f'pathtrace: background must be three finite values, got {background!r}')
    return tuple(float(part) for part in value)


def _miss_inputs(scene, light_pos, light_axes, direction, bsdf_pdf, delta, valid, background):
    """Check the arguments of ``light_miss``; return ``(dtype, light_pos, light_axes, direction, bsdf_pdf, delta,
    valid, background)`` with ``bsdf_pdf (nenv, nray)`` in its own dtype, ``delta`` bool and ``background`` a
    3-tuple of floats. ``dtype`` is the result type of the frames, ``direction`` and ``bsdf_pdf``.
    """
    dtype, light_pos, light_axes, (direction,), valid = _inputs(
        scene, light_pos, light_axes, (('direction', direction, 3),), valid, empty=True)
    bsdf_pdf = _floating('bsdf_pdf', bsdf_pdf)
    if bsdf_pdf.shape != valid.shape:
        raise ValueError(f'pathtrace: bsdf_pdf must have shape {valid.shape}, got {bsdf_pdf.shape}')
    delta = np.asarray(delta)
    if delta.shape != valid.shape:
        raise ValueError(f'pathtrace: delta must have shape {valid.shape}, got {delta.shape}')
    if delta.dtype != np.bool_:
        if delta.dtype not in (np.float32, np.float64):
            raise TypeError(f'pathtrace: delta must be boolean (or 0/1 floats), got {delta.dtype}')
        delta = delta > 0.5
    return (np.result_type(dtype, bsdf_pdf.dtype), light_pos, light_axes, direction, bsdf_pdf, delta, valid,
            _background(background))


def light_miss(scene, light_pos, light_axes, direction, bsdf_pdf, delta, valid, *, mis=True, camera=False,
               background=(0., 0., 0.)):
    """Light reaching rays that left the scene, MIS-weighted against light sampling: radiance (nenv, nray, 3).

    scene       the path tracing ``Scene``; it may have no light at all (then only ``background`` is seen).
    light_pos   (nenv, N, 3) and light_axes (nenv, N, 3, 3): the light frames (``host.light_frames``); the
                environment's axes give its frame, a sun's column 2 the direction it shines along.
    direction   (nenv, nray, 3) unit directions of the escaping rays.
    bsdf_pdf    (nenv, nray) solid-angle pdf of the scattering that produced each ray.
    delta       (nenv, nray) bool (or 0/1 floats): the ray came from a delta lobe or from the camera.
    valid       (nenv, nray) bool lane mask; invalid lanes give 0.
    mis         True when light sampling runs (``PathTrace.light_sampling``): the light found here is weighted by
                the power heuristic ``power_heuristic(bsdf_pdf, pdf_light)``; False: weight 1.
    camera      True for camera rays (bounce 0): an environment that is not ``visible`` shows ``background``.
    background  three floats: the radiance of the sky without an environment (weight 1).

    Without an environment the radiance is ``background``. With one it is the environment's radiance in the
    direction (``background`` instead for camera rays when the environment is not visible), weighted by 1 when
    ``delta`` or not ``mis``, else by ``power_heuristic(bsdf_pdf, pmf pdf_env)`` with ``pmf = 1 / N`` and
    ``pdf_env`` the solid-angle pdf of ``pathtrace_environment.reference.evaluate``. Every sun whose cone holds
    the direction (``dot(direction, -axis) >= cos_angle``) adds its radiance ``color / (2 pi (1 - cos_angle))``
    with the same weight rule and its pdf ``pmf / (2 pi (1 - cos_angle))``. Point, spot and directional (delta)
    lights and emissive geoms add nothing here. A zero or NaN direction is read as +z before any of these terms,
    and so is a zero or NaN direction in the environment's frame, as the kernels do. Results have the dtype of the
    frames, ``direction`` and ``bsdf_pdf``. Host NumPy (device "reference").

    Raises ValueError for a wrong shape or background, TypeError for wrong dtypes.
    """
    dtype, light_pos, light_axes, direction, bsdf_pdf, delta, valid, background = _miss_inputs(
        scene, light_pos, light_axes, direction, bsdf_pdf, delta, valid, background)
    lights = scene.lights
    count = len(lights.kind)
    nenv, nray = valid.shape
    d = _unit_or_up(direction.astype(dtype))
    bsdf_pdf = bsdf_pdf.astype(dtype)
    pmf = 1. / count if count else 0.
    weighted = bool(mis) & ~delta

    def weight(light_pdf):
        return np.where(weighted, power_heuristic(bsdf_pdf, light_pdf), 1.)

    radiance = np.broadcast_to(np.asarray(background, dtype=dtype), (nenv, nray, 3)).copy()
    light = _environment_light(scene)
    if light is not None and not (camera and not scene.settings.environment.visible):
        seen = np.zeros((nenv, nray, 3), dtype=dtype)
        env_pdf = np.zeros((nenv, nray), dtype=dtype)
        for env in np.flatnonzero(valid.any(axis=1)):
            table = _environment_table(scene, light_axes, env, light)
            local = _unit_or_up(np.where(valid[env][..., None], d[env].astype(np.float64), 0.) @ table.axes)
            seen[env], env_pdf[env] = _environment._evaluate_local(table, local, valid[env], dtype)
        color = np.asarray(lights.color[light], dtype=dtype)
        radiance = color * seen * weight(pmf * env_pdf)[..., None]

    table = _table(lights, count)
    for sun in np.flatnonzero(np.asarray(lights.kind) == SUN):
        unit, usable = _sun_unit(table[_ONE_MINUS, sun])
        if not usable:
            continue
        axis = light_axes[:, sun, :, 2].astype(dtype)[:, None, :]
        inside = -dot(d, axis) >= table[_COS_ANGLE, sun]
        color = np.asarray(lights.color[sun], dtype=np.float64) * unit
        contribution = color.astype(dtype) * weight(np.asarray(pmf * unit, dtype=dtype))[..., None]
        radiance = radiance + np.where(inside[..., None], contribution, 0.)
    return np.where(valid[..., None], radiance, 0.).astype(dtype)
