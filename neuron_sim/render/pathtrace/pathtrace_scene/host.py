"""Build the path tracing scene tables of a model on the host, and place the lights of a batch.

``scene(m, settings)`` checks that the model can be path traced and builds, once per model and per table
shaping settings, everything the stages read: the visible geoms, the two-level mesh acceleration (one
bounding box per mesh, then one per tile of ``TILE`` faces sorted along a Morton curve), per-face corner
data and tangents, the material of every geom (the ``MATERIAL`` columns, alpha, cutout threshold and
normal-map scale), the textures of the six material slots, the light list and the environment table. The
result is cached on the model. This runs on the host on every device; the kernels receive these tables as
inputs or constants.

``light_frames`` places the lights of every environment from the batch poses (host, every device).

``texture_image`` decodes one model texture or ``PathImage`` for one texture slot (host, every device).

Colours: the model's rgba colours and texture bytes are display (sRGB-encoded) values, as written in the
model file. They are decoded to linear values here, once, with ``decode_srgb``; the path tracer works in
linear radiance and encodes sRGB only for the final image. ``PathMaterial`` colours, the light colours and
the background are linear and are used as given.

Texture slots: a material's textures come from its MuJoCo texture roles. Base colour: the RGB role, else
RGBA. Emission: EMISSIVE. Roughness: ROUGHNESS, else ORM. Metallic: METALLIC, else ORM. Normal: NORMAL.
Alpha: OPACITY. A model whose ``mat_texid`` has one column gives the base colour only. ``PathMaterial``
texture fields override the slot (``False`` removes it). Textures apply to planes and to meshes with texture
coordinates. Alpha acts only through the cutout test, so the alpha slot is filled only for geoms whose
``alpha_cutoff`` is above 0; there, a 4-channel base colour image with no alpha texture gives its fourth
channel as the alpha.
"""

import dataclasses
import functools

import numpy as np

from neuron_sim.contact.wiring.nonconvex_mesh import decomposed, source_geoms, source_pieces
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.render.pathtrace.pathtrace_environment import host as environment_host
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    BOX, DIRECTIONAL, ENVIRONMENT, MAX_LIGHTS, POINT, RECT, SPHERE, SPOT, SUN, TEXTURE_SLOTS, TILE, Lights,
    PathImage, PathTrace, Scene,
)
from neuron_sim.runtime.layout_render import RayOptions, ray_geom_mask
from neuron_sim.types import GeomType

_PRIMITIVES = (GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE, GeomType.ELLIPSOID, GeomType.CYLINDER,
               GeomType.BOX)
_SUPPORTED = tuple(int(kind) for kind in _PRIMITIVES) + (int(GeomType.MESH),)
_TEXTURE_2D = 0
_ROLE_RGB, _ROLE_ROUGHNESS, _ROLE_METALLIC, _ROLE_NORMAL = 1, 3, 4, 5
_ROLE_OPACITY, _ROLE_EMISSIVE, _ROLE_RGBA, _ROLE_ORM = 6, 7, 8, 9
_SLOT_ROLES = {
    'base_color': (_ROLE_RGB, _ROLE_RGBA),
    'emission': (_ROLE_EMISSIVE,),
    'roughness': (_ROLE_ROUGHNESS, _ROLE_ORM),
    'metallic': (_ROLE_METALLIC, _ROLE_ORM),
    'normal': (_ROLE_NORMAL,),
    'alpha': (_ROLE_OPACITY,),
}
_COLOR_SLOTS = ('base_color', 'emission')
_CHANNELS = (1, 3, 4)
_ALPHA_OF_RGBA = 3
_LIGHT_KINDS = {'spot': SPOT, 'directional': DIRECTIONAL, 'point': POINT}
_KIND_NAMES = {SPOT: 'spot', DIRECTIONAL: 'directional', POINT: 'point'}
_EMITTERS = (SPHERE, RECT, BOX)
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
_MORTON_BITS = 10
_SRGB_KNEE = 0.04045
_DEGENERATE_UV = 1e-12


def _names(m, kind, count):
    """Names of the first ``count`` objects of one kind ('' when unnamed or when the model has no names)."""
    address = getattr(m, f'name_{kind}adr', None)
    names = getattr(m, 'names', None)
    if address is None or names is None or not count:
        return [''] * count
    buffer = bytes(np.asarray(names, dtype=np.uint8))
    result = []
    for index in range(count):
        start = int(address[index])
        stop = buffer.find(b'\0', start)
        result.append(buffer[start:stop if stop >= 0 else len(buffer)].decode())
    return result


def _name_index(names):
    """``{name: id}`` of the named objects in a list of names (the first id of a repeated name)."""
    result = {}
    for index, name in enumerate(names):
        if name and name not in result:
            result[name] = index
    return result


def _frozen(array):
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def _normalize(vectors):
    """Unit vectors along the last axis; zero vectors stay zero."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.where(length > 0, vectors / np.where(length > 0, length, 1), 0)


def decode_srgb(values):
    """Decode display (sRGB-encoded) values in [0, 1] to linear values; float64 of the input shape.

    ``x / 12.92`` up to 0.04045 and ``((x + 0.055) / 1.055)^2.4`` above, after clipping to [0, 1]. This is
    the inverse of the encoding of the final image (``pathtrace_film.reference.encode_srgb``). Host only.
    """
    x = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= _SRGB_KNEE, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def resolution(m):
    """``(width, height)`` shared by every camera of the model.

    Raises ValueError when the model has no camera, when the cameras differ in resolution or when a size is
    not positive. Host only.
    """
    if not m.ncam:
        raise ValueError('pathtrace: the model has no camera')
    sizes = np.asarray(m.cam_resolution).reshape(int(m.ncam), 2).astype(np.int64)
    distinct = sorted({(int(width), int(height)) for width, height in sizes})
    if len(distinct) != 1:
        raise ValueError(f'pathtrace: every camera must have the same resolution, got {distinct} (width, height)')
    width, height = distinct[0]
    if width <= 0 or height <= 0:
        raise ValueError(f'pathtrace: camera resolution must be positive, got ({width}, {height})')
    return width, height


def _check(m, settings):
    """Refuse models the path tracer cannot render; checked on every call, before the cache."""
    resolution(m)
    for camera, _ in settings.lenses:
        if camera >= m.ncam:
            raise ValueError(f'pathtrace: lens camera id {camera} is out of range (ncam={m.ncam})')
    nflex = int(getattr(m, 'nflex', 0) or 0)
    if nflex:
        names = ', '.join(name or f'flex[{index}]' for index, name in enumerate(_names(m, 'flex', nflex)))
        raise NotImplementedError(f'pathtrace: flex objects are not supported: {names}')


def _visible(m, settings):
    """Visible geoms: the ray query mask, minus geoms whose material alpha is 0."""
    visible = np.array(ray_geom_mask(m, RayOptions(geomgroup=settings.geomgroup)), dtype=bool)
    matid = np.asarray(m.geom_matid)
    material = np.flatnonzero(matid >= 0)
    if material.size:
        visible[material] &= np.asarray(m.mat_rgba)[matid[material], 3] != 0
    unsupported = np.flatnonzero(visible & ~np.isin(m.geom_type, _SUPPORTED))
    if unsupported.size:
        names = ', '.join(geom_name(m, index) for index in unsupported)
        raise NotImplementedError(f'pathtrace: heightfield and SDF geoms are not supported: {names}')
    return visible


def _material_column(m, name, ids):
    """``m.<name>[ids]`` as float64, or None when the model has no such array."""
    column = getattr(m, name, None)
    if column is None:
        return None
    return np.asarray(column, dtype=np.float64)[ids]


def _resolve(key, target, count, names, kind):
    """The index of an override target given by id or name; unknown targets raise ValueError."""
    if isinstance(target, str):
        if target in names:
            return names[target]
    elif 0 <= target < count:
        return target
    raise ValueError(f'pathtrace: unknown material key {key!r}: no {kind} {target!r} in the model')


def _geom_pieces(m, key, geom_names):
    """The model geom ids an override key ``('geom', id or name)`` covers.

    Geom ids and names are MJCF ids and names, as every render output reports them. On a model whose meshes
    contact ``Options(nonconvex=...)`` split into convex pieces, the key covers every piece of that MJCF geom
    (the first piece keeps the MJCF name; later MJCF geoms can have other model ids). On any other model the
    MJCF id is the model id.
    """
    if getattr(m, 'arrays', None) is None or not decomposed(m):
        return (_resolve(key, key[1], m.ngeom, geom_names, 'geom'),)
    target = key[1]
    if isinstance(target, str):
        source = int(source_geoms(m, np.asarray([_resolve(key, target, m.ngeom, geom_names, 'geom')]))[0])
    else:
        source = _resolve(key, target, int(m.nsourcegeom), {}, 'geom')
    return tuple(int(geom) for geom in source_pieces(m, [source]))


def _overrides(m, settings):
    """Per-geom override lists: material keys first (given order), then geom keys (given order).

    The lists are keyed by model (piece) geom id; a geom key names an MJCF geom (see ``_geom_pieces``).
    """
    if not settings.materials:
        return {}
    nmat = int(m.nmat)
    material_names = _name_index(_names(m, 'mat', nmat))
    geom_names = _name_index(_names(m, 'geom', m.ngeom))
    by_material, by_geom = {}, {}
    for key, value in settings.materials:
        if isinstance(key, tuple):
            for geom in _geom_pieces(m, key, geom_names):
                by_geom.setdefault(geom, []).append(value)
        else:
            material = _resolve(key, key, nmat, material_names, 'material')
            by_material.setdefault(material, []).append(value)
    matid = np.asarray(m.geom_matid)
    result = {}
    for material, values in by_material.items():
        for geom in np.flatnonzero(matid == material):
            result.setdefault(int(geom), []).extend(values)
    for geom, values in by_geom.items():
        result.setdefault(geom, []).extend(values)
    return result


def _materials(m, settings, layers):
    """Material rows (ngeom, 9), emission (ngeom, 3), alpha, alpha cutoff and normal scale (ngeom,).

    The model colour (``mat_rgba``, else ``geom_rgba``) is decoded from sRGB to a linear base colour, and the
    model emission is that linear colour times ``mat_emission``. Override colours are linear and kept as given.
    The emission, model or override, is multiplied by the emission strength (1 unless overridden). Alpha is
    the model rgba alpha (not decoded). ``layers`` are the per-geom overrides of ``_overrides``; a later layer
    wins field by field.
    """
    ngeom = m.ngeom
    matid = np.asarray(m.geom_matid).astype(np.int64)
    has = matid >= 0
    ids = matid[has]
    rgba = np.asarray(m.geom_rgba, dtype=np.float64)
    base = decode_srgb(rgba[:, :3])
    alpha = rgba[:, 3].copy()
    metallic = np.zeros(ngeom)
    roughness = np.full(ngeom, .5)
    specular = np.full(ngeom, .5)
    transmission = np.zeros(ngeom)
    ior = np.full(ngeom, 1.5)
    transmission_roughness = np.zeros(ngeom)
    strength = np.zeros(ngeom)
    emission_strength = np.ones(ngeom)
    cutoff = np.zeros(ngeom)
    normal_scale = np.ones(ngeom)
    if ids.size:
        material_rgba = np.asarray(m.mat_rgba, dtype=np.float64)[ids]
        base[has] = decode_srgb(material_rgba[:, :3])
        alpha[has] = material_rgba[:, 3]
        value = np.zeros(ids.size)
        reflectance = _material_column(m, 'mat_reflectance', ids)
        if reflectance is not None:
            value = reflectance
        metal = _material_column(m, 'mat_metallic', ids)
        if metal is not None:
            value = np.where(metal >= 0, metal, value)
        metallic[has] = np.clip(value, 0, 1)
        value = np.full(ids.size, .5)
        shininess = _material_column(m, 'mat_shininess', ids)
        if shininess is not None:
            value = np.sqrt(np.sqrt(2 / (128 * np.maximum(shininess, 0) + 2)))
        rough = _material_column(m, 'mat_roughness', ids)
        if rough is not None:
            value = np.where(rough >= 0, rough, value)
        roughness[has] = np.clip(value, 0, 1)
        spec = _material_column(m, 'mat_specular', ids)
        if spec is not None:
            specular[has] = np.clip(spec, 0, 1)
        emission = _material_column(m, 'mat_emission', ids)
        if emission is not None:
            strength[has] = np.maximum(emission, 0) * settings.emission_scale
    radiance = np.zeros((ngeom, 3))
    replaced = np.zeros(ngeom, dtype=bool)
    columns = ((metallic, 'metallic'), (roughness, 'roughness'), (specular, 'specular'),
               (transmission, 'transmission'), (ior, 'ior'), (transmission_roughness, 'transmission_roughness'),
               (alpha, 'alpha'), (cutoff, 'alpha_cutoff'), (normal_scale, 'normal_scale'),
               (emission_strength, 'emission_strength'))
    for geom, values in layers.items():
        for layer in values:
            if layer.base_color is not None:
                base[geom] = layer.base_color
            for column, field in columns:
                if getattr(layer, field) is not None:
                    column[geom] = getattr(layer, field)
            if layer.emission is not None:
                radiance[geom] = layer.emission
                replaced[geom] = True
    radiance = np.where(replaced[:, None], radiance, strength[:, None] * base) * emission_strength[:, None]
    rows = np.column_stack((base, metallic, roughness, specular, transmission, ior, transmission_roughness))
    dtype = m.dtype
    return (rows.astype(dtype), radiance.astype(dtype), alpha.astype(dtype), cutoff.astype(dtype),
            normal_scale.astype(dtype))


def _has_texcoord(m):
    """(nmesh,) bool: the mesh has texture coordinates."""
    address = getattr(m, 'mesh_texcoordadr', None)
    if address is None or getattr(m, 'mesh_texcoord', None) is None or getattr(m, 'mesh_facetexcoord', None) is None:
        return np.zeros(m.nmesh, dtype=bool)
    return np.asarray(address) >= 0


def _texels(m, texture):
    """uint8 texels (H, W, C) of model texture ``texture``, or None unless it is 2-D with 1, 3 or 4 channels."""
    tex_type = getattr(m, 'tex_type', None)
    height, width = int(m.tex_height[texture]), int(m.tex_width[texture])
    channels = int(m.tex_nchannel[texture])
    start = int(m.tex_adr[texture])
    stop = start + height * width * channels
    data = np.asarray(m.tex_data)
    if ((tex_type is not None and int(tex_type[texture]) != _TEXTURE_2D) or channels not in _CHANNELS
            or height <= 0 or width <= 0 or start < 0 or stop > data.size):
        return None
    return data[start:stop].reshape(height, width, channels).astype(np.uint8)


def _image(m, texture, slot, channel=0):
    """(H, W, 3) float32 image of a model texture id or a ``PathImage`` for ``slot``; None for an unusable
    model texture. The alpha slot replicates channel ``channel``; other slots replicate a single channel and
    drop a fourth one. Colour slots decode sRGB values (model textures always, images when ``srgb``)."""
    if isinstance(texture, PathImage):
        pixels = texture.pixels
        values = pixels / 255.0 if pixels.dtype == np.uint8 else pixels.astype(np.float64)
        srgb = texture.srgb
    else:
        texels = _texels(m, texture)
        if texels is None:
            return None
        values, srgb = texels / 255.0, True
    if slot == 'alpha':
        values = np.repeat(values[:, :, channel:channel + 1], 3, axis=2)
    else:
        values = np.repeat(values, 3, axis=2) if values.shape[2] == 1 else values[:, :, :3]
        if slot in _COLOR_SLOTS and srgb:
            values = decode_srgb(values)
    return values.astype(np.float32)


def _channels(m, texture):
    """Channels of a model texture id or a ``PathImage``."""
    if isinstance(texture, PathImage):
        return texture.channels
    return int(m.tex_nchannel[texture])


def _texture_target(m, value, slot, ntex, names):
    """A ``PathMaterial`` slot value resolved to a model texture id, a ``PathImage`` or False."""
    if value is False or isinstance(value, PathImage):
        return value
    field = f'{slot}_texture'
    if isinstance(value, str):
        if value not in names:
            raise ValueError(f'pathtrace: material {field} {value!r} names no texture in the model')
        texture = names[value]
    elif 0 <= value < ntex:
        texture = int(value)
    else:
        raise ValueError(f'pathtrace: material {field} {value!r} is out of range (ntex={ntex})')
    if _texels(m, texture) is None:
        raise ValueError(f'pathtrace: material {field} {value!r} is not a 2-D texture with 1, 3 or 4 channels')
    return texture


def _slot_overrides(m, settings, layers):
    """``{geom: {slot: texture id, PathImage or False}}`` from the overrides; a later layer wins per slot.

    Every texture named by ``settings.materials`` is checked, whether or not a geom uses it.
    """
    ntex = int(getattr(m, 'ntex', 0) or 0)
    names = _name_index(_names(m, 'tex', ntex))
    for _, material in settings.materials:
        for slot in TEXTURE_SLOTS:
            value = getattr(material, f'{slot}_texture')
            if value is not None:
                _texture_target(m, value, slot, ntex, names)
    result = {}
    for geom, values in layers.items():
        for layer in values:
            for slot in TEXTURE_SLOTS:
                value = getattr(layer, f'{slot}_texture')
                if value is not None:
                    result.setdefault(geom, {})[slot] = _texture_target(m, value, slot, ntex, names)
    return result


def _model_slots(m, has, ids, ntex):
    """``{slot: (ngeom,) int64}`` model texture id of every slot by the material texture roles (-1 none)."""
    ngeom = len(has)
    result = {slot: np.full(ngeom, -1, dtype=np.int64) for slot in TEXTURE_SLOTS}
    table = getattr(m, 'mat_texid', None)
    if table is None or not ids.size or not ntex:
        return result
    table = np.asarray(table)
    for slot, roles in _SLOT_ROLES.items():
        column = None
        if table.ndim == 1:
            if slot == 'base_color':
                column = table
        else:
            for role in roles:
                if role < table.shape[1]:
                    values = table[:, role]
                    column = values if column is None else np.where(column >= 0, column, values)
        if column is None:
            continue
        raw = result[slot]
        raw[has] = column[ids]
        raw[(raw < 0) | (raw >= ntex)] = -1
    return result


def _textures(m, settings, visible, layers, cutoff):
    """Texture index per geom and slot (into the returned tuple), texrepeat, texuniform and the images.

    Each image is decoded once per source and decoding (colour, data, alpha channel): one image may serve
    several slots and geoms. Base colour images come first, model textures in id order, so the base colour
    indices are those of a model without other slots.
    """
    ngeom = m.ngeom
    matid = np.asarray(m.geom_matid).astype(np.int64)
    has = matid >= 0
    ids = matid[has]
    texrepeat = np.ones((ngeom, 2), dtype=m.dtype)
    texuniform = np.zeros(ngeom, dtype=bool)
    if ids.size and getattr(m, 'mat_texrepeat', None) is not None:
        texrepeat[has] = np.asarray(m.mat_texrepeat)[ids]
    if ids.size and getattr(m, 'mat_texuniform', None) is not None:
        texuniform[has] = np.asarray(m.mat_texuniform)[ids] != 0
    slots = {slot: np.full(ngeom, -1, dtype=np.int32) for slot in TEXTURE_SLOTS}
    chosen = _slot_overrides(m, settings, layers)
    if not settings.textures:
        return slots, texrepeat, texuniform, ()
    ntex = int(getattr(m, 'ntex', 0) or 0)
    model = _model_slots(m, has, ids, ntex)
    geom_type = np.asarray(m.geom_type)
    mapped = geom_type == GeomType.PLANE
    mesh = geom_type == GeomType.MESH
    if mesh.any():
        dataid = np.asarray(m.geom_dataid)
        mapped |= mesh & _has_texcoord(m)[np.where(mesh, dataid, 0)]
    eligible = [int(geom) for geom in np.flatnonzero(visible & mapped)]
    sources = {slot: {} for slot in TEXTURE_SLOTS}
    for slot in TEXTURE_SLOTS:
        for geom in eligible:
            if slot == 'alpha' and not cutoff[geom] > 0:
                continue
            value = chosen.get(geom, {}).get(slot)
            if value is None and model[slot][geom] >= 0:
                value = int(model[slot][geom])
            if value is not None and value is not False:
                sources[slot][geom] = (value, 0)
    for geom in eligible:
        base = sources['base_color'].get(geom)
        if (cutoff[geom] > 0 and geom not in sources['alpha'] and chosen.get(geom, {}).get('alpha') is not False
                and base is not None and _channels(m, base[0]) == 4):
            sources['alpha'][geom] = (base[0], _ALPHA_OF_RGBA)
    images, index_of = [], {}
    for slot in TEXTURE_SLOTS:
        entries = sources[slot]
        from_model = sorted({entry for entry in entries.values() if not isinstance(entry[0], PathImage)})
        given = list(dict.fromkeys(entry for entry in entries.values() if isinstance(entry[0], PathImage)))
        for texture, channel in from_model + given:
            key = (texture, _decoding(slot, channel))
            if key not in index_of:
                image = _image(m, texture, slot, channel)
                index_of[key] = -1 if image is None else len(images)
                if image is not None:
                    images.append(_frozen(image))
        for geom, (texture, channel) in entries.items():
            slots[slot][geom] = index_of[(texture, _decoding(slot, channel))]
    return slots, texrepeat, texuniform, tuple(images)


def _decoding(slot, channel):
    """How a slot decodes its image: 'color', 'data' or ('alpha', channel); images are shared per decoding."""
    if slot == 'alpha':
        return ('alpha', channel)
    return 'color' if slot in _COLOR_SLOTS else 'data'


def _morton(points, low, high):
    """30-bit Morton codes of points inside the box [low, high] (10 bits per axis, x most significant)."""
    span = np.where(high - low > 0, high - low, 1)
    scale = 1 << _MORTON_BITS
    cell = np.clip(np.floor((points - low) / span * scale), 0, scale - 1).astype(np.int64)
    code = np.zeros(len(points), dtype=np.int64)
    for bit in range(_MORTON_BITS):
        for axis in range(3):
            code |= ((cell[:, axis] >> bit) & 1) << (3 * bit + 2 - axis)
    return code


def _face_range(m, mesh, count):
    start = int(m.mesh_faceadr[mesh])
    return start, start + count


def _corners(m, mesh, faces, vertices):
    """Smooth unit normals (T, 3, 3) and texture coordinates (T, 3, 2) of the faces ``faces`` of ``mesh``.

    A corner takes the model's vertex normal when it lies on the front side of the face (positive dot product
    with the winding normal; any side on a degenerate face), else the face normal. MuJoCo writes the placeholder
    (0, 0, 1) at a vertex whose faces all meet at a sharp angle (``smoothnormal="false"``, the default, drops every
    face more than about 37 degrees off the mean), so the corners of a box or octahedron can carry a normal that
    points behind the face.
    """
    count = len(faces)
    face_normal = _normalize(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]))
    normals = np.repeat(face_normal[:, None], 3, axis=1)
    normal_adr = getattr(m, 'mesh_normaladr', None)
    normal_table = getattr(m, 'mesh_normal', None)
    face_normals = getattr(m, 'mesh_facenormal', None)
    if (normal_adr is not None and normal_table is not None and face_normals is not None
            and int(normal_adr[mesh]) >= 0 and count):
        index = np.asarray(face_normals)[faces].astype(np.int64) + int(normal_adr[mesh])
        inside = (index >= 0) & (index < len(normal_table))
        smooth = np.asarray(normal_table, dtype=np.float64)[np.where(inside, index, 0)]
        length = np.linalg.norm(smooth, axis=-1, keepdims=True)
        smooth = smooth / np.where(length > 0, length, 1)
        # A degenerate face (zero winding normal) has no side to check: it keeps the vertex normals.
        degenerate = ~np.any(face_normal, axis=-1)[:, None]
        front = ((np.einsum('tki,ti->tk', smooth, face_normal) > 0) | degenerate)[..., None]
        usable = inside[..., None] & (length > 0) & front
        normals = np.where(usable, smooth, normals)
    uv = np.zeros((count, 3, 2))
    if _has_texcoord(m)[mesh] and count:
        index = np.asarray(m.mesh_facetexcoord)[faces].astype(np.int64) + int(m.mesh_texcoordadr[mesh])
        table = np.asarray(m.mesh_texcoord, dtype=np.float64)
        inside = (index >= 0) & (index < len(table))
        uv = np.where(inside[..., None], table[np.where(inside, index, 0)], 0)
    return normals, uv


def _face_tangents(vertices, uv):
    """Tangents (T, 4) of faces, from corners (T, 3, 3) and texture coordinates (T, 3, 2).

    Columns 0..2: the unit tangent along increasing u, ``(d2.v e1 - d1.v e2) / r`` with ``e = v_k - v_0``,
    ``d = uv_k - uv_0`` and ``r = d1.u d2.v - d2.u d1.v``, normalised; zero where ``|r| < 1e-12`` (no or
    degenerate texture coordinates). Column 3: the handedness ``w`` of the texture coordinates. The texture
    frame ``(T, B)`` satisfies ``T x B = (e1 x e2) / r``, so it is right-handed about the winding normal when
    ``r > 0``; ``w = -1`` where ``r <= -1e-12`` (a mirrored texture island) and ``+1`` everywhere else. Normal
    maps use the bitangent ``w (N x T)``.
    """
    e1, e2 = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    usable = np.abs(r) >= _DEGENERATE_UV
    tangent = (d2[:, 1:2] * e1 - d1[:, 1:2] * e2) / np.where(usable, r, 1.)[:, None]
    handedness = np.where(r <= -_DEGENERATE_UV, -1., 1.)
    return np.concatenate((_normalize(np.where(usable[:, None], tangent, 0.)), handedness[:, None]), axis=1)


def _meshes(m, visible, epsilon):
    """Mesh instances, Morton-sorted tiles, tile tables and per-face corner data and tangents."""
    dtype = m.dtype
    geom_type = np.asarray(m.geom_type)
    mesh_geoms = np.flatnonzero(visible & (geom_type == GeomType.MESH)).astype(np.int32)
    mesh_ids = np.asarray(m.geom_dataid)[mesh_geoms].astype(np.int32)
    nface = int(getattr(m, 'nmeshface', 0) or 0)
    corner_vertex = np.zeros((nface, 3, 3))
    corner_normal = np.zeros((nface, 3, 3))
    corner_uv = np.zeros((nface, 3, 2))
    face_tangent = np.zeros((nface, 4))
    bounds, table_start, coefs, tile_faces, tile_boxes = {}, {}, [], [], {}
    ntable = 0
    for mesh in np.unique(mesh_ids):
        mesh = int(mesh)
        coef = mesh_coef(m, mesh)
        count = coef.shape[1] // 5
        start, stop = _face_range(m, mesh, count)
        faces = np.arange(start, stop)
        local = np.asarray(m.mesh_face)[start:stop].astype(np.int64) + int(m.mesh_vertadr[mesh])
        vertices = np.asarray(m.mesh_vert, dtype=np.float64)[local].reshape(count, 3, 3)
        corner_vertex[start:stop] = vertices
        corner_normal[start:stop], corner_uv[start:stop] = _corners(m, mesh, faces, vertices)
        face_tangent[start:stop] = _face_tangents(vertices, corner_uv[start:stop])
        if count:
            low, high = vertices.reshape(-1, 3).min(axis=0), vertices.reshape(-1, 3).max(axis=0)
        else:
            low = high = np.zeros(3)
        bounds[mesh] = (low - epsilon, high + epsilon)
        order = np.argsort(_morton(vertices.mean(axis=1), low, high), kind='stable')
        ntile = -(-count // TILE)
        slots = np.full(ntile * TILE, -1, dtype=np.int64)
        slots[:count] = order
        slots = slots.reshape(ntile, TILE)
        real = slots >= 0
        safe = np.where(real, slots, 0)
        gathered = np.asarray(coef).reshape(10, count, 5)[:, safe] if count else np.zeros((10, 0, TILE, 5))
        gathered = np.where(real[None, :, :, None], gathered, 0)
        coefs.append(gathered.transpose(1, 0, 2, 3).reshape(ntile, 10, 5 * TILE))
        tile_faces.append(np.where(real, start + slots, -1))
        corners = vertices[safe] if count else np.zeros((0, TILE, 3, 3))
        lo = np.where(real[..., None, None], corners, np.inf).min(axis=(1, 2)) - epsilon
        hi = np.where(real[..., None, None], corners, -np.inf).max(axis=(1, 2)) + epsilon
        tile_boxes[mesh] = np.stack((lo, hi), axis=1).reshape(ntile, 2, 3)
        table_start[mesh] = ntable
        ntable += ntile
    nmg = len(mesh_geoms)
    mesh_aabb = np.zeros((nmg, 2, 3))
    instance_start = np.zeros(nmg + 1, dtype=np.int32)
    tile_instance, tile_table, tile_aabb = [], [], []
    for k, mesh in enumerate(mesh_ids):
        mesh = int(mesh)
        mesh_aabb[k] = bounds[mesh]
        ntile = len(tile_boxes[mesh])
        instance_start[k + 1] = instance_start[k] + ntile
        tile_instance.append(np.full(ntile, k, dtype=np.int32))
        tile_table.append(table_start[mesh] + np.arange(ntile, dtype=np.int32))
        tile_aabb.append(tile_boxes[mesh])
    return dict(
        mesh_geoms=mesh_geoms,
        mesh_ids=mesh_ids,
        mesh_aabb=mesh_aabb.astype(dtype),
        instance_start=instance_start,
        tile_instance=np.concatenate(tile_instance) if tile_instance else np.zeros(0, dtype=np.int32),
        tile_table=(np.concatenate(tile_table) if tile_table else np.zeros(0, dtype=np.int32)).astype(np.int32),
        tile_aabb=(np.concatenate(tile_aabb) if tile_aabb else np.zeros((0, 2, 3))).astype(dtype),
        tile_coef=(np.concatenate(coefs) if coefs else np.zeros((0, 10, 5 * TILE))).astype(dtype),
        tile_face=(np.concatenate(tile_faces) if tile_faces else np.zeros((0, TILE))).astype(np.int32),
        corner_vertex=corner_vertex.astype(dtype),
        corner_normal=corner_normal.astype(dtype),
        corner_uv=corner_uv.astype(dtype),
        face_tangent=face_tangent.astype(dtype),
    )


def _light_types(m):
    kinds = getattr(m, 'light_type', None)
    if kinds is not None:
        return np.asarray(kinds).astype(np.int64)
    directional = getattr(m, 'light_directional', None)
    if directional is not None:
        return np.where(np.asarray(directional) != 0, DIRECTIONAL, SPOT)
    return np.full(m.nlight, SPOT)


def _light_overrides(settings, nlight, names):
    """``{model light id: PathLight}`` of the overrides; unknown or repeated lights raise ValueError."""
    index = _name_index(names)
    result = {}
    for light in settings.lights:
        source = light.source
        if source is None:
            continue
        if isinstance(source, str):
            if source not in index:
                raise ValueError(f'pathtrace: unknown light override {source!r}: no light {source!r} in the model')
            target = index[source]
        elif 0 <= source < nlight:
            target = source
        else:
            raise ValueError(f'pathtrace: unknown light override {source!r}: light id out of range '
                             f'(nlight={nlight})')
        if target in result:
            label = names[target] or f'light[{target}]'
            raise ValueError(f'pathtrace: model light {label} is overridden twice (by id and by name)')
        result[target] = light
    return result


def _check_light_override(override, kind, label):
    """Refuse an override that changes the kind of model light ``label`` or gives fields its kind lacks."""
    name = _KIND_NAMES[kind]
    if override.kind is not None and _LIGHT_KINDS[override.kind] != kind:
        raise ValueError(f'pathtrace: the override of model light {label} may not change its kind '
                         f'({name}) to {override.kind}')
    if kind != DIRECTIONAL and override.angle is not None and override.angle > 0:
        raise ValueError(f'pathtrace: light angle does not apply to model light {label}, a {name} light')
    if kind != SPOT:
        for field in ('cutoff', 'exponent'):
            if getattr(override, field) is not None:
                raise ValueError(f'pathtrace: light {field} does not apply to model light {label}, a {name} light')


def _pick(override, field, model):
    """The override's ``field`` when it is given (not None), else the model value."""
    value = None if override is None else getattr(override, field)
    return model if value is None else value


def _model_light_rows(m, settings):
    """Rows of the active model lights, by id, with the overrides of ``settings.lights``."""
    rows = []
    nlight = int(getattr(m, 'nlight', 0) or 0)
    names = _names(m, 'light', nlight)
    overrides = _light_overrides(settings, nlight, names)
    if not nlight:
        return rows
    kinds = _light_types(m)
    active = getattr(m, 'light_active', None)
    intensity = getattr(m, 'light_intensity', None)
    cutoff = getattr(m, 'light_cutoff', None)
    exponent = getattr(m, 'light_exponent', None)
    castshadow = getattr(m, 'light_castshadow', None)
    for light in range(nlight):
        if active is not None and not active[light]:
            continue
        kind = int(kinds[light])
        label = names[light] or f'light[{light}]'
        if kind not in (SPOT, DIRECTIONAL, POINT):
            raise NotImplementedError(f'pathtrace: light {label} has an unsupported type {kind} '
                                      '(spot, directional and point lights are supported)')
        override = overrides.get(light)
        if override is not None:
            _check_light_override(override, kind, label)
        pick = functools.partial(_pick, override)
        gain = float(intensity[light]) if intensity is not None and intensity[light] > 0 else 1.
        gain = pick('intensity', gain)
        color = np.asarray(pick('color', m.light_diffuse[light]), dtype=np.float64) * gain * settings.light_scale
        degrees = pick('cutoff', float(cutoff[light]) if cutoff is not None else None)
        cos_cutoff = np.cos(np.radians(float(degrees))) if degrees is not None else -1.
        angle = pick('angle', 0.)
        cos_angle = 1.
        if kind == DIRECTIONAL and angle > 0:
            kind, cos_angle = SUN, float(np.cos(np.radians(angle) / 2))
        rows.append((kind, light, color, np.zeros(3), 0., cos_cutoff,
                     float(pick('exponent', float(exponent[light]) if exponent is not None else 0.)),
                     bool(pick('castshadow', bool(castshadow[light]) if castshadow is not None else True)),
                     cos_angle, False, np.zeros(3), np.zeros((3, 3))))
    return rows


def _world_light_rows(settings):
    """Rows of the new lights of ``settings.lights`` (source None), fixed in the world, in the given order."""
    rows = []
    for light in settings.lights:
        if light.source is not None:
            continue
        kind = _LIGHT_KINDS[light.kind]
        cos_angle = 1.
        if kind == DIRECTIONAL and light.angle > 0:
            kind, cos_angle = SUN, float(np.cos(np.radians(light.angle) / 2))
        position = np.zeros(3) if light.position is None else np.array(light.position, dtype=np.float64)
        axes = np.zeros((3, 3))
        if light.direction is not None:
            axes[:, 2] = light.direction
        spot = kind == SPOT
        rows.append((kind, -1, np.array(light.color, dtype=np.float64) * light.intensity, np.zeros(3), 0.,
                     float(np.cos(np.radians(light.cutoff))) if spot else -1.,
                     float(light.exponent) if spot else 0., bool(light.castshadow), cos_angle, True, position,
                     axes))
    return rows


def _lights(m, settings, visible, emission, environment, unsampled):
    """The light list: active model lights by id, new world lights, sampled emissive geoms by id, then the
    environment (last, when ``environment`` is a table).

    Emissive geoms marked in ``unsampled`` (an emission texture or an alpha cutout) are left out of the list:
    light sampling would see their flat, uncut emission, BSDF sampling the textured or cut one, and the power
    heuristic only combines estimates of the same light. They are found by BSDF sampling alone.
    """
    rows = _model_light_rows(m, settings) + _world_light_rows(settings)
    geom_light = np.full(m.ngeom, -1, dtype=np.int32)
    geom_type = np.asarray(m.geom_type)
    size = np.asarray(m.geom_size, dtype=np.float64)
    luminance = np.asarray(emission, dtype=np.float64) @ _LUMINANCE
    for geom in np.flatnonzero(visible & (luminance > 0) & ~unsampled):
        geom = int(geom)
        sx, sy, sz = size[geom]
        if geom_type[geom] == GeomType.SPHERE:
            kind, half, area = SPHERE, (sx, 0., 0.), 4 * np.pi * sx * sx
        elif geom_type[geom] == GeomType.PLANE and sx > 0 and sy > 0:
            kind, half, area = RECT, (sx, sy, 0.), 4 * sx * sy
        elif geom_type[geom] == GeomType.BOX:
            kind, half, area = BOX, (sx, sy, sz), 8 * (sx * sy + sy * sz + sz * sx)
        else:
            continue
        if not area > 0:
            continue
        geom_light[geom] = len(rows)
        rows.append((kind, geom, np.asarray(emission[geom], dtype=np.float64), np.array(half), float(area),
                     -1., 0., True, 1., False, np.zeros(3), np.zeros((3, 3))))
    if environment is not None:
        rows.append((ENVIRONMENT, -1, np.ones(3), np.zeros(3), 0., -1., 0., True, 1., False, np.zeros(3),
                     np.asarray(environment.axes, dtype=np.float64)))
    if len(rows) > MAX_LIGHTS:
        raise ValueError(f'pathtrace: the scene has {len(rows)} lights (active model lights, world lights, '
                         f'emissive sphere, plane and box geoms and the environment), more than '
                         f'MAX_LIGHTS={MAX_LIGHTS}')
    dtype = m.dtype
    count = len(rows)
    column = list(zip(*rows, strict=True)) if rows else [()] * 12
    return Lights(
        kind=_frozen(np.array(column[0], dtype=np.int32).reshape(count)),
        source=_frozen(np.array(column[1], dtype=np.int32).reshape(count)),
        color=_frozen(np.array(column[2], dtype=dtype).reshape(count, 3)),
        size=_frozen(np.array(column[3], dtype=dtype).reshape(count, 3)),
        area=_frozen(np.array(column[4], dtype=dtype).reshape(count)),
        cos_cutoff=_frozen(np.array(column[5], dtype=dtype).reshape(count)),
        exponent=_frozen(np.array(column[6], dtype=dtype).reshape(count)),
        castshadow=_frozen(np.array(column[7], dtype=bool).reshape(count)),
        geom_light=_frozen(geom_light),
        cos_angle=_frozen(np.array(column[8], dtype=dtype).reshape(count)),
        fixed=_frozen(np.array(column[9], dtype=bool).reshape(count)),
        fixed_pos=_frozen(np.array(column[10], dtype=dtype).reshape(count, 3)),
        fixed_axes=_frozen(np.array(column[11], dtype=dtype).reshape(count, 3, 3)),
    )


def _key(settings):
    """The settings fields that shape the scene tables."""
    return (settings.materials, settings.emission_scale, settings.light_scale, settings.textures,
            settings.geomgroup, settings.epsilon, settings.environment, settings.lights)


def _build(m, settings, key):
    epsilon = settings.epsilon * max(float(m.stat['extent']), 1.)
    visible = _visible(m, settings)
    geom_type = np.asarray(m.geom_type).astype(np.int32)
    primitives = []
    for kind in _PRIMITIVES:
        ids = np.flatnonzero(visible & (geom_type == kind)).astype(np.int32)
        if ids.size:
            primitives.append((kind, _frozen(ids)))
    layers = _overrides(m, settings)
    material, emission, alpha, alpha_cutoff, normal_scale = _materials(m, settings, layers)
    slots, texrepeat, texuniform, textures = _textures(m, settings, visible, layers, alpha_cutoff)
    meshes = _meshes(m, visible, epsilon)
    environment = None
    if settings.environment is not None:
        environment = environment_host.table(settings.environment)
    # Emitters whose emission varies over the surface or that a cutout opens are not sampled as lights.
    unsampled = ((slots['emission'] >= 0) | (slots['alpha'] >= 0)
                 | ((alpha_cutoff > 0) & (np.asarray(alpha) < alpha_cutoff)))
    lights = _lights(m, settings, visible, emission, environment, unsampled)
    return Scene(
        model=m,
        key=key,
        settings=settings,
        epsilon=epsilon,
        visible=_frozen(visible),
        primitives=tuple(primitives),
        geom_size=_frozen(np.asarray(m.geom_size, dtype=m.dtype)),
        geom_type=_frozen(geom_type),
        **{name: _frozen(value) for name, value in meshes.items()},
        material=_frozen(material),
        emission=_frozen(emission),
        texture=_frozen(slots['base_color']),
        texrepeat=_frozen(texrepeat),
        texuniform=_frozen(texuniform),
        textures=textures,
        lights=lights,
        alpha=_frozen(alpha),
        alpha_cutoff=_frozen(alpha_cutoff),
        cutout=_frozen(visible & (alpha_cutoff > 0)),
        normal_scale=_frozen(normal_scale),
        **{f'{slot}_texture': _frozen(slots[slot]) for slot in TEXTURE_SLOTS if slot != 'base_color'},
        environment=environment,
    )


def scene(m, settings=None):
    """Check the model and return its path tracing ``Scene`` for ``settings`` (default ``PathTrace()``).

    Raises ValueError when the model has no camera, the cameras differ in resolution, a lens names a missing
    camera, or there are more than ``MAX_LIGHTS`` lights (model lights, world lights, emitters and the
    environment together); NotImplementedError for visible heightfield or SDF geoms, flex objects and image
    lights; ValueError for an override key that names no material or geom. Also ValueError for:

    - a light override (``PathLight`` with a source) that names no model light or an id out of range, or the
      same model light overridden twice (by id and by name);
    - a light override that changes the kind of its model light, gives an angle to a point or spot light, or
      a cutoff or exponent to a light that is not a spot;
    - a texture override that names no texture of the model, an id out of range, or a model texture that is not
      2-D with 1, 3 or 4 channels (every texture of ``materials`` is checked, used or not);
    - an environment the environment table refuses.

    An override of an inactive model light changes nothing: the light stays off. ``light_scale`` multiplies
    every model light, overridden or not; world lights and the environment are used as given. Only the geoms
    of the ``geomgroup`` groups are visible (by default groups 0, 1 and 2). Tables are built once per model and
    per table-shaping settings (materials, emission and light scales, textures, geomgroup, epsilon, environment
    and lights) and cached on the model; the returned scene always carries ``settings``. Host only, on every
    device.
    """
    if settings is None:
        settings = PathTrace()
    elif not isinstance(settings, PathTrace):
        raise TypeError('pathtrace: settings must be a PathTrace')
    _check(m, settings)
    key = _key(settings)
    built = m.cache(('pathtrace_scene', key), lambda: _build(m, settings, key))
    if built.settings != settings:
        built = dataclasses.replace(built, settings=settings)
    return built


def light_frames(scene, geom_xpos, geom_xmat, light_xpos, light_xdir):
    """Per-environment light positions (nenv, N, 3) and axes (nenv, N, 3, 3) for the scene's light list.

    Model lights (spot, directional, point and suns made from directional lights) take ``light_xpos``; their
    axes are zero except column 2, the unit ``light_xdir`` (the direction the light points). Emissive geoms
    take their geom pose (``geom_xpos``, ``geom_xmat``). World lights take ``Lights.fixed_pos`` and
    ``Lights.fixed_axes``, the same in every environment; the environment takes its rotation from
    ``fixed_axes`` (position zero). ``geom_xpos`` (nenv, ngeom, 3), ``geom_xmat`` (nenv, ngeom, 3, 3) or
    (nenv, ngeom, 9), ``light_xpos`` and ``light_xdir`` (nenv, nlight, 3; read only when the scene has model
    lights). The result has the dtype of ``geom_xpos``. Host, every device.
    """
    lights = scene.lights
    geom_xpos = np.asarray(geom_xpos)
    ngeom = len(scene.geom_type)
    if geom_xpos.ndim != 3 or geom_xpos.shape[1:] != (ngeom, 3):
        raise ValueError(f'pathtrace: geom_xpos must have shape (nenv, {ngeom}, 3), got {geom_xpos.shape}')
    nenv = geom_xpos.shape[0]
    dtype = geom_xpos.dtype if geom_xpos.dtype.kind == 'f' else np.dtype(np.float64)
    geom_xmat = np.asarray(geom_xmat)
    if geom_xmat.size != nenv * ngeom * 9:
        raise ValueError(f'pathtrace: geom_xmat must have shape (nenv, {ngeom}, 3, 3), got {geom_xmat.shape}')
    geom_xmat = geom_xmat.reshape(nenv, ngeom, 3, 3)
    count = len(lights.kind)
    light_pos = np.zeros((nenv, count, 3), dtype=dtype)
    light_axes = np.zeros((nenv, count, 3, 3), dtype=dtype)
    kind = np.asarray(lights.kind)
    placed = np.asarray(lights.fixed) | (kind == ENVIRONMENT)
    model = ~placed & np.isin(kind, (SPOT, DIRECTIONAL, POINT, SUN))
    if model.any():
        source = lights.source[model]
        light_xpos, light_xdir = np.asarray(light_xpos), np.asarray(light_xdir)
        needed = int(source.max()) + 1
        for name, value in (('light_xpos', light_xpos), ('light_xdir', light_xdir)):
            if value.ndim != 3 or value.shape[0] != nenv or value.shape[1] < needed or value.shape[2] != 3:
                raise ValueError(f'pathtrace: {name} must have shape (nenv, nlight, 3), got {value.shape}')
        light_pos[:, model] = light_xpos[:, source]
        axes = np.zeros((nenv, len(source), 3, 3))
        axes[..., 2] = _normalize(np.asarray(light_xdir[:, source], dtype=np.float64))
        light_axes[:, model] = axes
    emitter = ~placed & np.isin(kind, _EMITTERS)
    if emitter.any():
        source = lights.source[emitter]
        light_pos[:, emitter] = geom_xpos[:, source]
        light_axes[:, emitter] = geom_xmat[:, source]
    if placed.any():
        light_pos[:, placed] = lights.fixed_pos[placed]
        light_axes[:, placed] = lights.fixed_axes[placed]
    return light_pos, light_axes


def geom_name(m, geom):
    """The name of geom ``geom``, or ``geom[<id>]`` when it has none."""
    geom = int(geom)
    if not 0 <= geom < m.ngeom:
        raise IndexError(f'pathtrace: geom id {geom} is out of range (ngeom={m.ngeom})')
    address = getattr(m, 'name_geomadr', None)
    names = getattr(m, 'names', None)
    if address is not None and names is not None:
        tail = bytes(np.asarray(names[int(address[geom]):], dtype=np.uint8))
        name = tail.split(b'\0', 1)[0].decode()
        if name:
            return name
    return f'geom[{geom}]'


def texture_image(m, texture, slot):
    """Decode one texture for a material slot: ``(H, W, 3)`` float32. Host only, on every device.

    ``texture`` is a model texture id or a ``PathImage``; ``slot`` one of ``TEXTURE_SLOTS``. uint8 values are
    divided by 255. Colour slots (base colour, emission) decode sRGB values to linear: model textures always,
    images when ``srgb`` is set. Data slots (roughness, metallic, normal, alpha) keep the raw values. A
    1-channel image is replicated to three channels and a fourth channel is dropped; the alpha slot replicates
    the red channel. Raises ValueError for an unknown slot, a texture id out of range or a model texture that
    is not 2-D with 1, 3 or 4 channels; TypeError for a texture that is neither an id nor a ``PathImage``.
    """
    if slot not in TEXTURE_SLOTS:
        raise ValueError(f'pathtrace: unknown texture slot {slot!r}; slots are {TEXTURE_SLOTS}')
    if not isinstance(texture, PathImage):
        if isinstance(texture, (bool, np.bool_)) or not isinstance(texture, (int, np.integer)):
            raise TypeError('pathtrace: texture must be a model texture id or a PathImage')
        ntex = int(getattr(m, 'ntex', 0) or 0)
        if not 0 <= texture < ntex:
            raise ValueError(f'pathtrace: texture id {texture} is out of range (ntex={ntex})')
        texture = int(texture)
    image = _image(m, texture, slot)
    if image is None:
        raise ValueError(f'pathtrace: texture {texture} is not a 2-D texture with 1, 3 or 4 channels')
    return image
