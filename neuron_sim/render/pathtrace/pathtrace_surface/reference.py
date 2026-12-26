"""The surface the path tracer finds at a hit, in NumPy: per-geom materials, textures, normal maps and cutouts.

``surface`` gathers the per-geom tables of the ``Scene`` by the geom id of every hit and applies the textures of
the geom's material slots (``TEXTURE_SLOTS`` of ``pathtrace_scene``):

- base colour: the RGB channels multiply the base colour (the albedo is the result);
- emission: the RGB channels multiply the emitted radiance;
- roughness: the green channel multiplies the roughness;
- metallic: the blue channel multiplies the metallic value;
- normal: a tangent-space normal map. ``t = 2 rgb - 1`` with ``t.x`` and ``t.y`` scaled by the geom's normal
  scale gives ``n = normalize(t.x T' + w t.y B + t.z N)`` in the frame of the shading normal ``N`` and the hit
  tangent ``T`` (``pathtrace_math.reference.perturb_normal``, ``B = N x T'``), where ``w`` is the texture
  handedness in the tangent's fourth column (-1 on mirrored texture coordinates, else +1; a tangent of width 3
  reads as +1). ``N`` is kept where the hit has no tangent, where
  ``n`` and ``N`` lie on different sides of the geometric normal, or where they lie on different sides of the
  direction ``wo`` (a mapped normal that would turn the surface away from the viewer);
- alpha: the red channel multiplies the opacity (``alpha``, ``cutout``).

Textures are looked up at the nearest texel with clamp to edge (``texture.texture_sample.reference``), at the
coordinates of ``texture_coordinates``; only planes and meshes with texture coordinates carry textures. The
shading normal is finally turned to the side of the geometric normal.

Every function runs on the host. Lanes that are not valid, miss (geom id -1) or hit a geom that is not visible
give zeros (``light`` -1, ``cut`` False). Float arguments are float32 or float64; results have their dtype.
"""

import numpy as np

from neuron_sim.render.pathtrace.pathtrace_math.reference import dot, perturb_normal
from neuron_sim.render.pathtrace.pathtrace_surface.static import Surface
from neuron_sim.render.texture.texture_sample.reference import sample_texture
from neuron_sim.types import GeomType

_FLOATS = (np.dtype(np.float32), np.dtype(np.float64))
_RED, _GREEN, _BLUE = 0, 1, 2
_METALLIC, _ROUGHNESS = 3, 4


def _float(name, value):
    """A float32 or float64 array; TypeError otherwise."""
    array = np.asarray(value)
    if array.dtype not in _FLOATS:
        raise TypeError(f'pathtrace: {name} must be float32 or float64, got {array.dtype}')
    return array


def texture_coordinates(scene, geomid, uv):
    """Texture lookup coordinates in [0, 1] (top left (0, 0)) of hits with raw coordinates ``uv``.

    geomid  (...) int geom ids of the hits, -1 for none.
    uv      (..., 2) raw texture coordinates of the ``Hit`` (planes: local x, y; meshes: interpolated corners).

    Planes: ``uv * texrepeat`` when the material repeats per unit length (``texuniform``) or the plane is
    infinite (a size of 0), else ``((x + sx) / (2 sx), (y + sy) / (2 sy)) * texrepeat``. Meshes and other geoms:
    ``uv * texrepeat``. Then every coordinate wraps (``u - floor(u)``) and ``v`` flips to ``1 - v`` because texture
    rows run top down. Entries with ``geomid < 0`` are 0. Which geoms are sampled at all is decided by
    ``scene.texture`` (planes and meshes with texture coordinates). Host, every device.
    """
    uv = _float('uv', uv)
    geomid = np.asarray(geomid)
    if geomid.dtype == np.bool_ or geomid.dtype.kind not in 'iu':
        raise TypeError(f'pathtrace: geomid must hold integer geom ids, got {geomid.dtype}')
    if uv.shape != (*geomid.shape, 2):
        raise ValueError(f'pathtrace: uv must have shape {(*geomid.shape, 2)}, got {uv.shape}')
    dtype = uv.dtype
    known = geomid >= 0
    geom = np.where(known, geomid, 0)
    repeat = np.asarray(scene.texrepeat)[geom].astype(dtype)
    size = np.asarray(scene.geom_size)[geom, :2].astype(dtype)
    plane = known & (np.asarray(scene.geom_type)[geom] == GeomType.PLANE)
    finite = (size[..., 0] > 0) & (size[..., 1] > 0)
    stretch = plane & finite & ~np.asarray(scene.texuniform, dtype=bool)[geom]
    half = np.where(stretch[..., None], size, 1)
    coords = np.where(stretch[..., None], (uv + half) / (2 * half), uv) * repeat
    coords = coords - np.floor(coords)
    coords = np.stack((coords[..., 0], 1 - coords[..., 1]), axis=-1)
    return np.where(known[..., None], coords, 0).astype(dtype)


# Argument checks shared with the kernel role.


def _geomid(geomid, function):
    """Integer geom ids of shape ``(nenv, nray)``."""
    geomid = np.asarray(geomid)
    if geomid.dtype == np.bool_ or geomid.dtype.kind not in 'iu':
        raise TypeError(f'{function}: geomid must hold integer geom ids, got {geomid.dtype}')
    if geomid.ndim != 2:
        raise ValueError(f'{function}: geomid must have shape (nenv, nray), got {geomid.shape}')
    return geomid


def _valid(valid, shape, function):
    valid = np.asarray(valid)
    if valid.dtype != np.bool_:
        raise TypeError(f'{function}: valid must be boolean, got {valid.dtype}')
    if valid.shape != shape:
        raise ValueError(f'{function}: valid must have shape {shape}, got {valid.shape}')
    return valid


def _tangent(tangent, shape, function):
    """The hit tangent as ``(*shape, 4)``: a float32 or float64 array of width 4 passes through, one of width 3
    (no handedness column) gets ``w = +1`` appended in its dtype. TypeError or ValueError otherwise."""
    tangent = np.asarray(tangent)
    if tangent.dtype not in _FLOATS:
        raise TypeError(f'{function}: tangent must be float32 or float64, got {tangent.dtype}')
    if tangent.shape not in ((*shape, 3), (*shape, 4)):
        raise ValueError(f'{function}: tangent must have shape {(*shape, 4)} (or {(*shape, 3)}, read as '
                         f'right-handed), got {tangent.shape}')
    if tangent.shape[-1] == 4:
        return tangent
    return np.concatenate((tangent, np.ones((*shape, 1), tangent.dtype)), axis=-1)


def _inputs(geomid, valid, function, **fields):
    """Checked ``(geomid, valid, dtype, fields)``; ``fields`` maps names to ``(array, width)``.

    Every field must be float32 or float64 of shape ``(nenv, nray, width)``; the fields are cast to their common
    dtype, which is returned.
    """
    geomid = _geomid(geomid, function)
    valid = _valid(valid, geomid.shape, function)
    arrays = {}
    for name, (value, width) in fields.items():
        array = np.asarray(value)
        if array.dtype not in _FLOATS:
            raise TypeError(f'{function}: {name} must be float32 or float64, got {array.dtype}')
        if array.shape != (*geomid.shape, width):
            raise ValueError(f'{function}: {name} must have shape {(*geomid.shape, width)}, got {array.shape}')
        arrays[name] = array
    dtype = np.result_type(*arrays.values())
    return geomid, valid, dtype, {name: array.astype(dtype, copy=False) for name, array in arrays.items()}


def _found(scene, geomid, valid):
    """Lanes that are valid and hit a visible geom of the scene."""
    visible = np.asarray(scene.visible, dtype=bool)
    known = valid & (geomid >= 0) & (geomid < visible.size)
    return known & visible[np.where(known, geomid, 0)]


def _lookup(scene, table, geom, found, coords):
    """``(rgb, sampled)`` of the texture slot ``table`` ((ngeom,) int32 ids into ``scene.textures``) per lane.

    ``rgb (..., 3)`` has the dtype of ``coords``; ``sampled`` is False where the lane has no hit or its geom has no
    texture in the slot (then ``rgb`` is 0).
    """
    texid = np.where(found, np.asarray(table)[geom], -1).astype(np.int32)
    use = texid >= 0
    if not scene.textures or not use.any():
        return np.zeros((*found.shape, 3), coords.dtype), np.zeros(found.shape, bool)
    rgb, sampled = sample_texture(scene.textures, texid, coords, use)
    return np.asarray(rgb, coords.dtype), np.asarray(sampled, bool)


def _coordinates(scene, geomid, found, uv):
    return texture_coordinates(scene, np.where(found, geomid, -1), uv)


def _alpha(scene, geomid, found, uv, dtype):
    """Opacity per lane: the geom alpha times the red channel of its alpha texture; 0 without a hit."""
    geom = np.where(found, geomid, 0)
    value = np.where(found, np.asarray(scene.alpha)[geom], 0).astype(dtype)
    if scene.textures:
        rgb, sampled = _lookup(scene, scene.alpha_texture, geom, found, _coordinates(scene, geomid, found, uv))
        value = np.where(sampled, value * rgb[..., _RED], value)
    return value.astype(dtype, copy=False)


def _normal_map(scene, geom, found, coords, normal, shading, tangent, wo):
    """The shading normal with the normal map of every lane's geom applied, as described in the module.

    ``tangent (..., 4)``: the unit tangent and the texture handedness ``w``; the map's y component is negated
    where ``w < 0``, which turns the bitangent ``N x T'`` into ``w (N x T')``.
    """
    rgb, sampled = _lookup(scene, scene.normal_texture, geom, found, coords)
    if not sampled.any():
        return shading
    dtype = shading.dtype
    scale = np.asarray(scene.normal_scale)[geom].astype(dtype)
    sign = np.where(tangent[..., 3] < 0, -1, 1).astype(dtype)
    local = 2 * rgb - 1
    local = np.stack((local[..., 0] * scale, local[..., 1] * scale * sign, local[..., 2]), axis=-1).astype(dtype)
    mapped = perturb_normal(shading, tangent[..., :3], local)
    same_side = dot(mapped, normal) * dot(shading, normal) > 0
    faces_wo = dot(wo, mapped) * dot(wo, shading) > 0
    use = sampled & same_side & faces_wo
    return np.where(use[..., None], mapped, shading).astype(dtype, copy=False)


def surface(scene, geomid, uv, normal, shading, tangent, wo, valid):
    """The ``Surface`` of every hit: textured material, emission, light index, mapped shading normal, albedo.

    scene    the ``pathtrace_scene.static.Scene``.
    geomid   (nenv, nray) int geom ids of the hits, -1 for a miss.
    uv       (nenv, nray, 2) raw texture coordinates of the hits.
    normal   (nenv, nray, 3) unit geometric normals; shading (nenv, nray, 3) unit shading normals.
    tangent  (nenv, nray, 4) hit tangents: the unit tangent (0 where there is none) and the texture handedness
             ``w`` (``pathtrace_intersect.static.Hit``). A width-3 array is accepted and read as ``w = +1``.
    wo       (nenv, nray, 3) unit directions toward the previous path vertex.
    valid    (nenv, nray) bool.

    Returns ``Surface(material (nenv, nray, 9), emitted (nenv, nray, 3), light (nenv, nray) int32,
    shading (nenv, nray, 3), albedo (nenv, nray, 3))`` in the common dtype of the float arguments; lanes that are
    not valid or have no hit on a visible geom are zero, ``light`` -1. Without textures the material, emission
    and shading normal are the scene's rows and the given normal, unchanged. Raises TypeError for wrong dtypes
    and ValueError for wrong shapes. Host, every device.
    """
    tangent = _tangent(tangent, _geomid(geomid, 'surface').shape, 'surface')
    geomid, valid, dtype, fields = _inputs(geomid, valid, 'surface', uv=(uv, 2), normal=(normal, 3),
                                           shading=(shading, 3), tangent=(tangent, 4), wo=(wo, 3))
    uv, normal, shading = fields['uv'], fields['normal'], fields['shading']
    found = _found(scene, geomid, valid)
    geom = np.where(found, geomid, 0)
    material = np.where(found[..., None], np.asarray(scene.material)[geom], 0).astype(dtype)
    emitted = np.where(found[..., None], np.asarray(scene.emission)[geom], 0).astype(dtype)
    light = np.where(found, np.asarray(scene.lights.geom_light)[geom], -1).astype(np.int32)
    if scene.textures:
        coords = _coordinates(scene, geomid, found, uv)
        rgb, sampled = _lookup(scene, scene.texture, geom, found, coords)
        material[..., :3] = np.where(sampled[..., None], material[..., :3] * rgb, material[..., :3])
        rgb, sampled = _lookup(scene, scene.emission_texture, geom, found, coords)
        emitted = np.where(sampled[..., None], emitted * rgb, emitted)
        rgb, sampled = _lookup(scene, scene.roughness_texture, geom, found, coords)
        material[..., _ROUGHNESS] = np.where(sampled, material[..., _ROUGHNESS] * rgb[..., _GREEN],
                                             material[..., _ROUGHNESS])
        rgb, sampled = _lookup(scene, scene.metallic_texture, geom, found, coords)
        material[..., _METALLIC] = np.where(sampled, material[..., _METALLIC] * rgb[..., _BLUE],
                                            material[..., _METALLIC])
        shading = _normal_map(scene, geom, found, coords, normal, shading, fields['tangent'], fields['wo'])
    shading = np.where((dot(shading, normal) < 0)[..., None], -shading, shading)
    shading = np.where(found[..., None], shading, 0).astype(dtype)
    albedo = material[..., :3].copy()
    return Surface(material.astype(dtype, copy=False), emitted.astype(dtype, copy=False), light, shading,
                   albedo.astype(dtype, copy=False))


def alpha(scene, geomid, uv, valid):
    """Opacity of every hit: the geom alpha times the red channel of its alpha texture; ``(nenv, nray)``.

    Arguments as ``surface``. Lanes that are not valid or have no hit on a visible geom are 0. Returns the dtype
    of ``uv``. Host, every device.
    """
    geomid, valid, dtype, fields = _inputs(geomid, valid, 'alpha', uv=(uv, 2))
    found = _found(scene, geomid, valid)
    return _alpha(scene, geomid, found, fields['uv'], dtype)


def cutout(scene, geomid, uv, valid):
    """Which hits an alpha cutout lets rays pass through: ``scene.cutout[geom] & (alpha < alpha_cutoff[geom])``.

    Arguments as ``surface``; returns ``(nenv, nray)`` bool, False where the lane is not valid or has no hit on a
    visible geom. Host, every device.
    """
    geomid, valid, dtype, fields = _inputs(geomid, valid, 'cutout', uv=(uv, 2))
    found = _found(scene, geomid, valid)
    geom = np.where(found, geomid, 0)
    candidate = found & np.asarray(scene.cutout, dtype=bool)[geom]
    if not candidate.any():
        return np.zeros(geomid.shape, bool)
    value = _alpha(scene, geomid, found, fields['uv'], dtype)
    return candidate & (value < np.asarray(scene.alpha_cutoff)[geom].astype(dtype))
