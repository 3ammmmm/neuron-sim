"""Path tracing settings, surface materials, lights and the scene tables the path tracer reads.

``PathTrace`` holds the settings of one render. ``PathMaterial`` holds the surface overrides of a material or
a geom, ``PathLight`` a light fixed in the world or the overrides of a model light, ``PathEnvironment`` the
light that surrounds the scene, ``PathImage`` a texture or environment image given by the user and
``Denoise`` the settings of the denoising filter. ``Lights`` and ``Scene`` are the tables that
``pathtrace_scene.host.scene`` builds on the host from a model; every device reads the same tables.

Conventions shared by every path tracing stage:

- ``MISS`` is the distance of a miss and the "unbounded" ray length.
- A mesh is cut into tiles of ``TILE`` faces (one tensor-engine block each), bounded by boxes.
- A material row has the ``MATERIAL`` columns.
- Light kinds: ``SPOT``, ``DIRECTIONAL`` and ``POINT`` are delta lights (model lights or lights fixed in the
  world); ``SPHERE``, ``RECT`` and ``BOX`` are emissive geoms that are sampled as area lights; ``SUN`` is a
  directional light with an angular size, sampled over its cone; ``ENVIRONMENT`` is the environment light.
- ``TEXTURE_SLOTS`` are the texture roles of a material, ``OUTPUTS`` the images a render can return,
  ``TONEMAPS`` the tone curves of the display images and ``ENV_TEXELS`` the default texel budget of an
  environment image.
"""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neuron_sim.render.core.camera_lens.static import Lens

MISS = float(np.finfo(np.float32).max)
TILE = 102
MAX_LIGHTS = 64
MATERIAL = ('red', 'green', 'blue', 'metallic', 'roughness', 'specular', 'transmission', 'ior',
            'transmission_roughness')
SPOT, DIRECTIONAL, POINT = 0, 1, 2
SPHERE, RECT, BOX = 3, 4, 5
SUN, ENVIRONMENT = 6, 7
VISUAL_GROUPS = (True, True, True, False, False, False)
TEXTURE_SLOTS = ('base_color', 'emission', 'roughness', 'metallic', 'normal', 'alpha')
OUTPUTS = ('linear', 'srgb', 'albedo', 'normal', 'depth', 'segmentation', 'denoised', 'denoised_srgb')
TONEMAPS = ('none', 'filmic')
ENV_TEXELS = 2048

_REAL = (int, float, np.integer, np.floating)
_BOOL = (bool, np.bool_)
_LIGHT_KINDS = ('point', 'spot', 'directional')
_DENOISED = ('denoised', 'denoised_srgb')


def _integer(name, value, low, high=None):
    """An int in [low, high]; bools are refused."""
    if isinstance(value, _BOOL) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'pathtrace: {name} must be an integer')
    value = int(value)
    if value < low or (high is not None and value > high):
        bound = f'in [{low}, {high}]' if high is not None else f'>= {low}'
        raise ValueError(f'pathtrace: {name} must be {bound}, got {value}')
    return value


def _real(name, value, low=None, high=None, positive=False):
    """A finite float in [low, high] (or > 0 when ``positive``); bools are refused."""
    if isinstance(value, _BOOL) or not isinstance(value, _REAL):
        raise TypeError(f'pathtrace: {name} must be a real number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'pathtrace: {name} must be finite, got {value}')
    if positive and value <= 0:
        raise ValueError(f'pathtrace: {name} must be > 0, got {value}')
    if (low is not None and value < low) or (high is not None and value > high):
        bound = f'in [{low}, {high}]' if high is not None else f'>= {low}'
        raise ValueError(f'pathtrace: {name} must be {bound}, got {value}')
    return value


def _flag(name, value):
    if not isinstance(value, _BOOL):
        raise TypeError(f'pathtrace: {name} must be a bool')
    return bool(value)


def _triple(name, value):
    """Three real numbers as a float64 array of shape (3,); not checked for finiteness."""
    if isinstance(value, (str, bytes)):
        raise TypeError(f'pathtrace: {name} must be three real numbers')
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f'pathtrace: {name} must be three real numbers') from error
    if array.dtype.kind not in 'iuf':
        raise TypeError(f'pathtrace: {name} must be three real numbers')
    if array.shape != (3,):
        raise ValueError(f'pathtrace: {name} must have three values, got shape {array.shape}')
    return array.astype(np.float64)


def _color(name, value):
    """Three finite values >= 0 as a tuple of float."""
    array = _triple(name, value)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f'pathtrace: {name} must be finite and >= 0, got {tuple(array.tolist())}')
    return tuple(float(item) for item in array)


def _vector(name, value):
    """Three finite values as a tuple of float."""
    array = _triple(name, value)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'pathtrace: {name} must be finite, got {tuple(array.tolist())}')
    return tuple(float(item) for item in array)


def _direction(name, value):
    """Three finite values, not all zero, as a unit tuple of float."""
    array = np.asarray(_vector(name, value))
    norm = float(np.linalg.norm(array))
    if norm == 0:
        raise ValueError(f'pathtrace: {name} must not be zero')
    return tuple(float(item) for item in array / norm)


def _strength(name, value):
    """A light strength as ``(color, intensity)``: one value scales white, three values are the colour."""
    if isinstance(value, _REAL) and not isinstance(value, _BOOL):
        return (1., 1., 1.), _real(name, value, 0.)
    return _color(name, value), 1.


def _pairs(name, value):
    """A mapping or an iterable of (key, value) pairs as a list of 2-tuples."""
    if isinstance(value, Mapping):
        return list(value.items())
    if isinstance(value, (str, bytes)):
        raise TypeError(f'pathtrace: {name} must be a mapping or (key, value) pairs')
    try:
        items = list(value)
    except TypeError as error:
        raise TypeError(f'pathtrace: {name} must be a mapping or (key, value) pairs') from error
    pairs = []
    for item in items:
        if isinstance(item, (str, bytes)) or not isinstance(item, (tuple, list)) or len(item) != 2:
            raise TypeError(f'pathtrace: {name} must be a mapping or (key, value) pairs, got {item!r}')
        pairs.append((item[0], item[1]))
    return pairs


def _id_or_name(value):
    """An int id >= 0 or a non-empty str name, or None when the value is neither."""
    if isinstance(value, str):
        return value if value else None
    if isinstance(value, (int, np.integer)) and not isinstance(value, _BOOL):
        return int(value) if value >= 0 else None
    return None


def _material_key(key):
    """Normalise a material override key: material id, material name or ('geom', id or name)."""
    if isinstance(key, _BOOL) or not isinstance(key, (int, np.integer, str, tuple, list)):
        raise TypeError(f"pathtrace: material key {key!r} is not a material id, a material name "
                        "or ('geom', geom id or name)")
    if isinstance(key, (tuple, list)):
        if len(key) == 2 and isinstance(key[0], str) and key[0] == 'geom':
            target = _id_or_name(key[1])
            if target is not None:
                return ('geom', target)
    else:
        target = _id_or_name(key)
        if target is not None:
            return target
    raise ValueError(f"pathtrace: material key {key!r} is not a material id, a material name "
                     "or ('geom', geom id or name)")


def _texture(name, value):
    """A texture slot: None, False, a model texture id >= 0, a model texture name or a ``PathImage``."""
    if value is None or isinstance(value, PathImage):
        return value
    if isinstance(value, _BOOL):
        if value:
            raise TypeError(f'pathtrace: {name} must be None, False, a texture id, a texture name or a PathImage '
                            '(True is not a texture)')
        return False
    if isinstance(value, (int, np.integer, str)):
        target = _id_or_name(value)
        if target is None:
            raise ValueError(f'pathtrace: {name} must be a texture id >= 0 or a non-empty texture name, '
                             f'got {value!r}')
        return target
    raise TypeError(f'pathtrace: {name} must be None, False, a texture id, a texture name or a PathImage')


@dataclass(frozen=True, eq=False)
class PathImage:
    """A texture or environment image given by the user. Frozen; equal and hashed by content.

    pixels  array (H, W) or (H, W, C) with C 1, 3 or 4 channels and H, W >= 1; uint8 or float. Stored as a
            read-only contiguous copy: uint8 values are kept, floats become float32 and must be finite and
            >= 0; a 2-D array becomes (H, W, 1).
    srgb    True when the colours are display-encoded: colour slots (base colour, emission) and environments
            decode them to linear values. Data slots (roughness, metallic, normal, alpha) always read the raw
            values. uint8 values are divided by 255 first in every case. Float environment images are linear
            radiance whatever this flag says.
    digest  sha256 hex digest of the pixel dtype, shape and bytes, computed at construction.

    Two images are equal when their digests and ``srgb`` flags are equal; the hash uses the same pair, so
    settings that hold images can key caches. Invalid values raise ``ValueError`` (``TypeError`` for values of
    the wrong type).
    """

    pixels: Any = field(repr=False)
    srgb: bool = True
    digest: str = field(init=False, default='')

    def __post_init__(self):
        put = object.__setattr__
        put(self, 'srgb', _flag('image srgb', self.srgb))
        put(self, 'pixels', self._pixels(self.pixels))
        digest = hashlib.sha256(f'{self.pixels.dtype.str}|{self.pixels.shape}|'.encode())
        digest.update(self.pixels.tobytes())
        put(self, 'digest', digest.hexdigest())

    @staticmethod
    def _pixels(value):
        if isinstance(value, (str, bytes)):
            raise TypeError('pathtrace: image pixels must be an array of uint8 or float values')
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as error:
            raise TypeError('pathtrace: image pixels must be an array of uint8 or float values') from error
        if array.dtype == np.uint8:
            pixels = np.array(array, dtype=np.uint8, order='C', copy=True)
        elif array.dtype.kind == 'f':
            with np.errstate(over='ignore', invalid='ignore'):
                pixels = np.array(array, dtype=np.float32, order='C', copy=True)
        else:
            raise TypeError(f'pathtrace: image pixels must be uint8 or float, got {array.dtype}')
        if pixels.ndim == 2:
            pixels = pixels[:, :, None]
        if pixels.ndim != 3 or pixels.shape[2] not in (1, 3, 4):
            raise ValueError(f'pathtrace: image pixels must have shape (H, W) or (H, W, C) with C 1, 3 or 4, '
                             f'got {array.shape}')
        if pixels.shape[0] < 1 or pixels.shape[1] < 1:
            raise ValueError(f'pathtrace: image pixels must have at least one row and one column, got {array.shape}')
        if pixels.dtype == np.float32 and (not np.all(np.isfinite(pixels)) or np.any(pixels < 0)):
            raise ValueError('pathtrace: float image pixels must be finite and >= 0')
        pixels = np.ascontiguousarray(pixels)
        pixels.setflags(write=False)
        return pixels

    def __eq__(self, other):
        if not isinstance(other, PathImage):
            return NotImplemented
        return (self.digest, self.srgb) == (other.digest, other.srgb)

    def __hash__(self):
        return hash((self.digest, self.srgb))

    @property
    def height(self):
        """Rows of the image."""
        return int(self.pixels.shape[0])

    @property
    def width(self):
        """Columns of the image."""
        return int(self.pixels.shape[1])

    @property
    def channels(self):
        """Channels per pixel: 1, 3 or 4."""
        return int(self.pixels.shape[2])


@dataclass(frozen=True)
class PathMaterial:
    """Surface overrides for the path tracer; a field left None keeps the value derived from the model.

    base_color              linear RGB albedo, three values >= 0.
    metallic                0 dielectric .. 1 metal (the base colour tints the reflection).
    roughness               0 mirror-like .. 1 rough, for the glossy lobe.
    specular                strength of the dielectric reflection, 0 .. 1 (0.5 is a common dielectric).
    transmission            0 opaque .. 1 glass.
    ior                     index of refraction of the glass lobe, > 0.
    emission                linear emitted radiance; it replaces the model emission (``PathTrace.emission_scale``
                            does not apply to it).
    emission_strength       multiplies the emission colour, the model's or the given one, >= 0 (default 1).
    transmission_roughness  roughness of the glass lobe, 0 .. 1: 0 is smooth glass (a mirror-like refraction),
                            > 0 rough glass with a GGX microfacet distribution (model default 0).
    alpha                   opacity, 0 .. 1 (default: the alpha of the model rgba colour).
    alpha_cutoff            0 .. 1. A hit whose alpha (``alpha`` times the alpha texture) is below the cutoff is
                            not a surface: rays pass through it. 0 (the default) never cuts. Cutouts act on
                            planes and on meshes with texture coordinates, where textures apply.
    base_color_texture, emission_texture, roughness_texture, metallic_texture, normal_texture, alpha_texture
                            one texture per slot of ``TEXTURE_SLOTS``: None keeps the model texture of that role,
                            an int or str picks a model texture by id or name, a ``PathImage`` gives an image,
                            False removes the slot's texture even when the model has one.
    normal_scale            scales the tangent-plane part of normal-map normals, finite (default 1).

    Texture slots:

    - base colour: the RGB channels multiply the base colour; with 4 channels and no alpha texture, the
      fourth channel multiplies the alpha.
    - emission: the RGB channels multiply the emitted radiance. An emitter with an emission texture (or with an
      alpha cutout) is not sampled as a light; BSDF sampling alone finds it, so it is noisier but unbiased.
    - roughness: the green channel multiplies the roughness.
    - metallic: the blue channel multiplies the metallic value (so one metallic-roughness image may be given
      to both slots).
    - normal: a tangent-space normal map; RGB in [0, 1] maps to ``2 rgb - 1``. The frame is
      ``(T, w N x T, N)`` with ``T`` along increasing u and ``w`` the handedness of the face's texture
      coordinates (-1 on a mirrored texture island of a mesh, where v turns the other way; +1 elsewhere and on
      planes), so the green channel tilts the normal the same way on mirrored and on other texture islands.
    - alpha: the red channel multiplies the alpha.

    Invalid values raise ``ValueError`` (``TypeError`` for values of the wrong type).
    """

    base_color: tuple | None = None
    metallic: float | None = None
    roughness: float | None = None
    specular: float | None = None
    transmission: float | None = None
    ior: float | None = None
    emission: tuple | None = None
    emission_strength: float | None = None
    transmission_roughness: float | None = None
    alpha: float | None = None
    alpha_cutoff: float | None = None
    base_color_texture: Any = None
    emission_texture: Any = None
    roughness_texture: Any = None
    metallic_texture: Any = None
    normal_texture: Any = None
    alpha_texture: Any = None
    normal_scale: float | None = None

    def __post_init__(self):
        put = object.__setattr__
        for name in ('base_color', 'emission'):
            value = getattr(self, name)
            if value is not None:
                put(self, name, _color(f'material {name}', value))
        for name in ('metallic', 'roughness', 'specular', 'transmission', 'transmission_roughness', 'alpha',
                     'alpha_cutoff'):
            value = getattr(self, name)
            if value is not None:
                put(self, name, _real(f'material {name}', value, 0., 1.))
        if self.ior is not None:
            put(self, 'ior', _real('material ior', self.ior, positive=True))
        if self.emission_strength is not None:
            put(self, 'emission_strength', _real('material emission_strength', self.emission_strength, 0.))
        if self.normal_scale is not None:
            put(self, 'normal_scale', _real('material normal_scale', self.normal_scale))
        for slot in TEXTURE_SLOTS:
            name = f'{slot}_texture'
            put(self, name, _texture(f'material {name}', getattr(self, name)))

    @classmethod
    def diffuse(cls, color):
        """A Lambertian surface of albedo ``color``: no metal, no dielectric reflection, no glass.

        Parameters
        ----------
        color : sequence of float
            Linear albedo, three values.

        Returns
        -------
        PathMaterial

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        return cls(base_color=color, metallic=0., specular=0., transmission=0.)

    @classmethod
    def metal(cls, color, roughness=0.2):
        """A metal whose reflection is tinted by ``color``, with GGX ``roughness``.

        Parameters
        ----------
        color : sequence of float
            Linear reflection tint, three values.
        roughness : float, optional
            0 mirror-like .. 1 rough (default 0.2).

        Returns
        -------
        PathMaterial

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        return cls(base_color=color, metallic=1., roughness=roughness, transmission=0.)

    @classmethod
    def glass(cls, ior=1.5, color=(1., 1., 1.), roughness=0.):
        """Glass of index of refraction ``ior``, its transmission tinted by ``color``.

        Parameters
        ----------
        ior : float, optional
            Index of refraction (default 1.5).
        color : sequence of float, optional
            Linear transmission tint, three values (default white).
        roughness : float, optional
            Transmission roughness: 0 (default) is smooth glass, > 0 rough (frosted) glass.

        Returns
        -------
        PathMaterial

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        return cls(base_color=color, metallic=0., transmission=1., ior=ior, transmission_roughness=roughness)

    @classmethod
    def emitter(cls, radiance):
        """A black surface that emits the linear ``radiance`` and reflects nothing.

        Parameters
        ----------
        radiance : sequence of float
            Linear emitted radiance, three values.

        Returns
        -------
        PathMaterial

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        return cls(base_color=(0., 0., 0.), metallic=0., specular=0., transmission=0., emission=radiance)

    @classmethod
    def cutout(cls, texture, cutoff=0.5):
        """A cutout: the red channel of ``texture`` is the alpha, and hits with alpha below ``cutoff`` let rays
        through. Every other field keeps the model value.

        Parameters
        ----------
        texture : int, str or PathImage
            The alpha texture: a model texture by id or name, or an image.
        cutoff : float, optional
            Alpha below which rays pass, 0 .. 1 (default 0.5).

        Returns
        -------
        PathMaterial

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        return cls(alpha_texture=texture, alpha_cutoff=cutoff)


@dataclass(frozen=True)
class PathLight:
    """A light fixed in the world, or the overrides of a model light. Frozen and hashable.

    source      None: a new light fixed in the world, the same in every environment. An int model light id
                or a str model light name: overrides of that model light; a field left None keeps the model
                value.
    kind        'point', 'spot' or 'directional'. Required for a new light. An override may give the kind of
                the model light but not change it (the scene refuses a different kind).
    color       linear colour, three values >= 0 (default (1, 1, 1) for a new light).
    intensity   multiplies ``color``, >= 0 (default 1 for a new light). Point and spot lights give a radiant
                intensity that falls off as ``1 / r^2``; a directional light gives the irradiance at normal
                incidence (of the whole disc for a sun).
    position    world position of a new point or spot light, three finite values (required for them).
    direction   the direction a new spot or directional light points, three finite values, not all zero;
                stored normalised (required for them).
    angle       degrees in [0, 180), directional lights only: the angular diameter. > 0 makes a sun that is
                sampled over its cone; 0 a delta light (default 0 for a new light).
    cutoff      degrees in (0, 180], spot lights only: the cutoff angle (default 45 for a new light).
    exponent    >= 0, spot lights only: the attenuation exponent (default 0 for a new light).
    castshadow  whether the light is shadowed (default True for a new light).

    The pose of a model light comes from the model, so an override may not give ``position`` or
    ``direction``. Fields that do not apply to the kind (``angle`` on a point or spot light, ``cutoff`` or
    ``exponent`` on a light that is not a spot, ``position`` on a directional light, ``direction`` on a
    point light) raise ``ValueError`` whenever the kind is known; the scene checks overrides that give no
    kind against the model light. Invalid values raise ``ValueError`` (``TypeError`` for values of the
    wrong type).
    """

    source: int | str | None = None
    kind: str | None = None
    color: tuple | None = None
    intensity: float | None = None
    position: tuple | None = None
    direction: tuple | None = None
    angle: float | None = None
    cutoff: float | None = None
    exponent: float | None = None
    castshadow: bool | None = None

    def __post_init__(self):
        put = object.__setattr__
        put(self, 'source', self._source(self.source))
        put(self, 'kind', self._kind(self.kind))
        if self.color is not None:
            put(self, 'color', _color('light color', self.color))
        if self.intensity is not None:
            put(self, 'intensity', _real('light intensity', self.intensity, 0.))
        if self.position is not None:
            put(self, 'position', _vector('light position', self.position))
        if self.direction is not None:
            put(self, 'direction', _direction('light direction', self.direction))
        if self.angle is not None:
            angle = _real('light angle', self.angle, 0.)
            if angle >= 180:
                raise ValueError(f'pathtrace: light angle must be in [0, 180), got {angle}')
            put(self, 'angle', angle)
        if self.cutoff is not None:
            put(self, 'cutoff', _real('light cutoff', self.cutoff, 0., 180., positive=True))
        if self.exponent is not None:
            put(self, 'exponent', _real('light exponent', self.exponent, 0.))
        if self.castshadow is not None:
            put(self, 'castshadow', _flag('light castshadow', self.castshadow))
        if self.source is None:
            self._new()
        else:
            self._override()

    @staticmethod
    def _source(value):
        if value is None:
            return None
        if isinstance(value, _BOOL) or not isinstance(value, (int, np.integer, str)):
            raise TypeError('pathtrace: light source must be None, a model light id or a model light name')
        target = _id_or_name(value)
        if target is None:
            raise ValueError(f'pathtrace: light source must be a light id >= 0 or a non-empty light name, '
                             f'got {value!r}')
        return target

    @staticmethod
    def _kind(value):
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError(f'pathtrace: light kind must be one of {_LIGHT_KINDS}')
        if value not in _LIGHT_KINDS:
            raise ValueError(f'pathtrace: light kind must be one of {_LIGHT_KINDS}, got {value!r}')
        return value

    def _applies(self, kind):
        """Refuse the fields that do not apply to ``kind``."""
        unused = {'point': ('direction', 'angle', 'cutoff', 'exponent'),
                  'spot': ('angle',),
                  'directional': ('position', 'cutoff', 'exponent')}[kind]
        for name in unused:
            if getattr(self, name) is not None:
                if name == 'angle' and self.angle == 0:
                    continue
                raise ValueError(f'pathtrace: light {name} does not apply to a {kind} light')

    def _new(self):
        if self.kind is None:
            raise ValueError("pathtrace: a new light (source None) needs a kind: 'point', 'spot' or 'directional'")
        self._applies(self.kind)
        if self.kind in ('point', 'spot') and self.position is None:
            raise ValueError(f'pathtrace: a new {self.kind} light needs a position')
        if self.kind in ('spot', 'directional') and self.direction is None:
            raise ValueError(f'pathtrace: a new {self.kind} light needs a direction')
        defaults = {'color': (1., 1., 1.), 'intensity': 1., 'castshadow': True}
        if self.kind == 'directional':
            defaults['angle'] = 0.
        if self.kind == 'spot':
            defaults.update(cutoff=45., exponent=0.)
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)

    def _override(self):
        for name in ('position', 'direction'):
            if getattr(self, name) is not None:
                raise ValueError(f'pathtrace: an override of model light {self.source!r} keeps the model pose; '
                                 f'it may not give a {name}')
        if self.kind is not None:
            self._applies(self.kind)

    @classmethod
    def sun(cls, direction=(0., 0., -1.), irradiance=(1., 1., 1.), angle=0.53):
        """A sun fixed in the world, shining along ``direction``, of angular diameter ``angle`` degrees.

        Parameters
        ----------
        direction : sequence of float, optional
            Direction the light shines along, three values (default straight down).
        irradiance : float or sequence of float, optional
            Irradiance at normal incidence: three values (a colour) or one value (white); default white 1.
        angle : float, optional
            Angular diameter in degrees (default 0.53).

        Returns
        -------
        PathLight

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        color, intensity = _strength('light irradiance', irradiance)
        return cls(kind='directional', direction=direction, color=color, intensity=intensity, angle=angle)

    @classmethod
    def point(cls, position, intensity=(1., 1., 1.)):
        """A point light fixed in the world at ``position``.

        Parameters
        ----------
        position : sequence of float
            World position, three values.
        intensity : float or sequence of float, optional
            Three values (a colour) or one value (white); default white 1.

        Returns
        -------
        PathLight

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        color, intensity = _strength('light intensity', intensity)
        return cls(kind='point', position=position, color=color, intensity=intensity)

    @classmethod
    def spot(cls, position, direction, intensity=(1., 1., 1.), cutoff=45., exponent=0.):
        """A spot light fixed in the world at ``position`` pointing along ``direction``.

        Parameters
        ----------
        position : sequence of float
            World position, three values.
        direction : sequence of float
            Direction the spot points along, three values.
        intensity : float or sequence of float, optional
            Three values (a colour) or one value (white); default white 1.
        cutoff : float, optional
            Cutoff angle in degrees, in (0, 180] (default 45).
        exponent : float, optional
            Attenuation exponent (default 0).

        Returns
        -------
        PathLight

        Raises
        ------
        TypeError, ValueError
            A value has the wrong type or is out of range.
        """
        color, intensity = _strength('light intensity', intensity)
        return cls(kind='spot', position=position, direction=direction, color=color, intensity=intensity,
                   cutoff=cutoff, exponent=exponent)


@dataclass(frozen=True)
class PathEnvironment:
    """The light that surrounds the scene: a constant colour or an equirectangular image. Frozen and hashable.

    color     linear colour, three values >= 0.
    image     None, or a ``PathImage`` in the equirectangular layout: row 0 looks straight up (+z), column 0
              looks along ``-x`` (azimuth -pi), the azimuth grows with the column. Float images are linear
              radiance; uint8 images are decoded from sRGB when ``image.srgb``.
    strength  multiplies the radiance, >= 0.
    rotation  degrees about +z, finite: the environment frame is the world rotated by this angle.
    texels    int >= 1: the image is box-filtered by halving until it has at most this many texels.
    visible   True: camera rays that leave the scene see the environment. False: they see
              ``PathTrace.background``, and the environment only lights the scene.

    The radiance in a direction is ``color * strength * image(direction)`` (the image term is 1 without an
    image). The environment is importance sampled and found by scattered rays, both weighted by multiple
    importance sampling. Invalid values raise ``ValueError`` (``TypeError`` for values of the wrong type).
    """

    color: tuple = (1., 1., 1.)
    image: PathImage | None = None
    strength: float = 1.
    rotation: float = 0.
    texels: int = ENV_TEXELS
    visible: bool = True

    def __post_init__(self):
        put = object.__setattr__
        put(self, 'color', _color('environment color', self.color))
        if self.image is not None and not isinstance(self.image, PathImage):
            raise TypeError('pathtrace: environment image must be None or a PathImage')
        put(self, 'strength', _real('environment strength', self.strength, 0.))
        put(self, 'rotation', _real('environment rotation', self.rotation))
        put(self, 'texels', _integer('environment texels', self.texels, 1))
        put(self, 'visible', _flag('environment visible', self.visible))


@dataclass(frozen=True)
class Denoise:
    """Settings of the edge-avoiding a-trous denoising filter (Dammertz et al. 2010). Frozen and hashable.

    iterations       filter passes, 1 .. 8; pass i spaces its taps ``2^i`` pixels apart.
    sigma_color      colour edge width, > 0 (halved every two passes).
    sigma_normal     normal edge width, > 0.
    sigma_depth      depth edge width relative to the pixel depth, > 0.
    sigma_albedo     albedo edge width, > 0.
    demodulate       True divides the image by the albedo before filtering and multiplies it back after, so
                     texture detail is kept.
    temporal         True blends each frame with the previous frames of the step loop, reprojected to the
                     current camera; pixels whose history does not match restart.
    max_frames       most frames in the running mean, >= 1.
    depth_tolerance  relative depth difference up to which a reprojected pixel is accepted, > 0.

    Invalid values raise ``ValueError`` (``TypeError`` for values of the wrong type).
    """

    iterations: int = 5
    sigma_color: float = 0.6
    sigma_normal: float = 0.2
    sigma_depth: float = 0.05
    sigma_albedo: float = 0.1
    demodulate: bool = True
    temporal: bool = False
    max_frames: int = 16
    depth_tolerance: float = 0.02

    def __post_init__(self):
        put = object.__setattr__
        put(self, 'iterations', _integer('denoise iterations', self.iterations, 1, 8))
        for name in ('sigma_color', 'sigma_normal', 'sigma_depth', 'sigma_albedo', 'depth_tolerance'):
            put(self, name, _real(f'denoise {name}', getattr(self, name), positive=True))
        for name in ('demodulate', 'temporal'):
            put(self, name, _flag(f'denoise {name}', getattr(self, name)))
        put(self, 'max_frames', _integer('denoise max_frames', self.max_frames, 1))


@dataclass(frozen=True)
class PathTrace:
    """Settings of one path traced render. Frozen and hashable; mappings are stored as tuples of pairs.

    spp             samples per pixel, >= 1.
    bounces         most scattering events per path, >= 0 (0: only emitters and the background are seen).
    rr_depth        Russian roulette starts at this bounce index, >= 0.
    seed            random key word, an integer in [0, 2**32).
    background      constant linear radiance of the world (rays that leave the scene), three values >= 0.
                    With an ``environment`` it is only what camera rays see when the environment is not
                    visible.
    exposure        linear gain applied when the image is resolved, >= 0.
    clamp           > 0 limits the largest component of every added contribution (fewer fireflies); 0 off.
    jitter          True samples random positions inside each pixel; False samples pixel centres.
    light_sampling  True samples lights at every bounce and weights both strategies (multiple importance
                    sampling); False finds emitters, suns and the environment only by following the surface
                    scattering.
    materials       ``{key: PathMaterial}`` overrides, as a mapping or pairs. A key is a material id (int),
                    a material name (str) or ``('geom', geom id or name)`` for one geom; geom keys win over
                    material keys. Geom ids and names are MJCF ids and names, as the segmentation reports
                    them: on a Sim whose meshes contact ``Options(nonconvex=...)`` splits, the key covers
                    every convex piece of that geom. Stored as a tuple of pairs in the given order.
    emission_scale  multiplies the emission of the model materials, >= 0.
    light_scale     multiplies the intensity of the model lights, >= 0.
    textures        use the model's 2-D textures (and the ``PathImage`` textures of ``materials``) on planes
                    and on meshes with texture coordinates.
    geomgroup       six group flags selecting the visible geoms by ``geom_group``; the default
                    ``VISUAL_GROUPS`` shows groups 0, 1 and 2 and hides 3, 4 and 5, where models usually keep
                    their collision geoms. None (or an empty sequence) shows every group.
    lenses          ``{camera id: Lens}`` per camera lens, as a mapping or pairs; stored as a tuple of pairs
                    sorted by camera id. Cameras not listed are pinholes.
    epsilon         ray offset off surfaces, relative to ``max(model extent, 1)``, > 0.
    environment     None, or a ``PathEnvironment`` that lights the scene from every direction.
    lights          ``PathLight`` values, as an iterable; stored as a tuple in the given order. A light with a
                    source overrides that model light (each model light at most once); the others are new
                    lights fixed in the world.
    cutout_layers   how many cutout surfaces (``PathMaterial.alpha_cutoff``) one ray may pass, >= 0; after
                    that a cut surface is opaque.
    outputs         the images a render returns, a sequence of distinct names from ``OUTPUTS``, stored as a
                    tuple in the given order. None: ``('linear', 'srgb')``, plus ``('denoised',
                    'denoised_srgb')`` when ``denoise`` is set. The ``denoised`` outputs need ``denoise``.
    denoise         None, or the ``Denoise`` settings of the filter that makes the ``denoised`` images.
    tonemap         the tone curve of the display images ``srgb`` and ``denoised_srgb``, one of ``TONEMAPS``:
                    'none' clips, 'filmic' compresses highlights (Narkowicz 2015). Linear images are not
                    tone mapped.
    every           >= 0. N >= 1 renders a frame after every N-th step when these settings are
                    ``Options.pathtrace``; 0 renders only on request.
    resident        True keeps the path state and the film on the device for every bounce and sample on
                    simulator and trainium (one download per render); False runs the stages one by one with
                    the live paths gathered on the host between them. Device cpu gives the same
                    image either way.

    Lighting: only these light the scene.

    - Active model lights: point, spot and directional, with the overrides of ``lights``. Point and spot
      lights fall off as ``1 / r^2``; the model's ``light_attenuation`` is not used.
    - New lights of ``lights``: point, spot and directional lights fixed in the world. A directional light
      with an angular size (``PathLight.angle > 0``, see ``PathLight.sun``) is a sun with soft shadows.
    - Emissive sphere, finite plane (one-sided) and box geoms, sampled as area lights; other emissive geoms
      are seen when a path hits them.
    - ``environment`` for rays that leave the scene, else ``background``.

    The model headlight and ambient light are not used, and the default background is black, so a model
    with no light and no emissive material renders black: add a light, an emissive material, an environment
    or a background.

    Colours: the model's rgba colours and texture bytes are sRGB-encoded display values; they are decoded
    to linear values before shading. ``PathMaterial`` colours, light colours, the environment colour and
    ``background`` are linear.

    Invalid values raise ``ValueError`` (``TypeError`` for values of the wrong type).
    """

    spp: int = 16
    bounces: int = 4
    rr_depth: int = 3
    seed: int = 0
    background: tuple = (0., 0., 0.)
    exposure: float = 1.
    clamp: float = 0.
    jitter: bool = True
    light_sampling: bool = True
    materials: Any = ()
    emission_scale: float = 1.
    light_scale: float = 1.
    textures: bool = True
    geomgroup: Any = VISUAL_GROUPS
    lenses: Any = ()
    epsilon: float = 1e-4
    environment: PathEnvironment | None = None
    lights: Any = ()
    cutout_layers: int = 4
    outputs: Any = None
    denoise: Denoise | None = None
    tonemap: str = 'none'
    every: int = 0
    resident: bool = False

    def __post_init__(self):
        put = object.__setattr__
        put(self, 'spp', _integer('spp', self.spp, 1))
        put(self, 'bounces', _integer('bounces', self.bounces, 0))
        put(self, 'rr_depth', _integer('rr_depth', self.rr_depth, 0))
        put(self, 'seed', _integer('seed', self.seed, 0, 2**32 - 1))
        put(self, 'background', _color('background', self.background))
        for name in ('exposure', 'clamp', 'emission_scale', 'light_scale'):
            put(self, name, _real(name, getattr(self, name), 0.))
        for name in ('jitter', 'light_sampling', 'textures', 'resident'):
            put(self, name, _flag(name, getattr(self, name)))
        put(self, 'epsilon', _real('epsilon', self.epsilon, positive=True))
        put(self, 'materials', self._materials(self.materials))
        put(self, 'geomgroup', self._geomgroup(self.geomgroup))
        put(self, 'lenses', self._lenses(self.lenses))
        if self.environment is not None and not isinstance(self.environment, PathEnvironment):
            raise TypeError('pathtrace: environment must be None or a PathEnvironment')
        put(self, 'lights', self._lights(self.lights))
        put(self, 'cutout_layers', _integer('cutout_layers', self.cutout_layers, 0))
        if self.denoise is not None and not isinstance(self.denoise, Denoise):
            raise TypeError('pathtrace: denoise must be None or a Denoise')
        put(self, 'outputs', self._outputs(self.outputs, self.denoise))
        put(self, 'tonemap', self._tonemap(self.tonemap))
        put(self, 'every', _integer('every', self.every, 0))

    @staticmethod
    def _materials(value):
        result, seen = [], set()
        for key, material in _pairs('materials', value):
            key = _material_key(key)
            if not isinstance(material, PathMaterial):
                raise TypeError(f'pathtrace: materials[{key!r}] must be a PathMaterial')
            if key in seen:
                raise ValueError(f'pathtrace: material key {key!r} is given twice')
            seen.add(key)
            result.append((key, material))
        return tuple(result)

    @staticmethod
    def _geomgroup(value):
        if value is None:
            return None
        if isinstance(value, (str, bytes)):
            raise TypeError('pathtrace: geomgroup must be None or six group flags')
        try:
            flags = np.asarray(value)
        except (TypeError, ValueError) as error:
            raise TypeError('pathtrace: geomgroup must be None or six group flags') from error
        if flags.size == 0:
            # An empty sequence (np.asarray gives it dtype float64) means no group filter, as None does.
            return None
        if flags.dtype.kind not in 'biu':
            raise TypeError('pathtrace: geomgroup must be None or six group flags')
        if flags.shape != (6,):
            raise ValueError(f'pathtrace: geomgroup must contain six group flags, got shape {flags.shape}')
        return tuple(bool(flag) for flag in flags)

    @staticmethod
    def _lenses(value):
        result = {}
        for camera, lens in _pairs('lenses', value):
            camera = _integer('lens camera id', camera, 0)
            if not isinstance(lens, Lens):
                raise TypeError(f'pathtrace: lenses[{camera}] must be a camera Lens')
            if camera in result:
                raise ValueError(f'pathtrace: lens camera id {camera} is given twice')
            result[camera] = lens
        return tuple(sorted(result.items()))

    @staticmethod
    def _lights(value):
        if isinstance(value, (str, bytes, Mapping, PathLight)):
            raise TypeError('pathtrace: lights must be an iterable of PathLight')
        try:
            items = tuple(value)
        except TypeError as error:
            raise TypeError('pathtrace: lights must be an iterable of PathLight') from error
        seen = set()
        for index, light in enumerate(items):
            if not isinstance(light, PathLight):
                raise TypeError(f'pathtrace: lights[{index}] must be a PathLight')
            if light.source is None:
                continue
            if light.source in seen:
                raise ValueError(f'pathtrace: model light {light.source!r} is overridden twice')
            seen.add(light.source)
        return items

    @staticmethod
    def _outputs(value, denoise):
        if value is None:
            return ('linear', 'srgb') + (_DENOISED if denoise is not None else ())
        if isinstance(value, (str, bytes, Mapping)):
            raise TypeError(f'pathtrace: outputs must be None or a sequence of names from {OUTPUTS}')
        try:
            names = tuple(value)
        except TypeError as error:
            raise TypeError(f'pathtrace: outputs must be None or a sequence of names from {OUTPUTS}') from error
        if not names:
            raise ValueError('pathtrace: outputs must name at least one output')
        for name in names:
            if not isinstance(name, str):
                raise TypeError(f'pathtrace: outputs must be names from {OUTPUTS}, got {name!r}')
            if name not in OUTPUTS:
                raise ValueError(f'pathtrace: unknown output {name!r}; outputs are {OUTPUTS}')
        if len(set(names)) != len(names):
            raise ValueError(f'pathtrace: outputs must be distinct, got {names}')
        if denoise is None and any(name in _DENOISED for name in names):
            raise ValueError('pathtrace: the denoised outputs need denoise=Denoise(...)')
        return names

    @staticmethod
    def _tonemap(value):
        if not isinstance(value, str):
            raise TypeError(f'pathtrace: tonemap must be one of {TONEMAPS}')
        if value not in TONEMAPS:
            raise ValueError(f'pathtrace: tonemap must be one of {TONEMAPS}, got {value!r}')
        return value


@dataclass(frozen=True, eq=False)
class Lights:
    """The lights the path tracer samples, in this order: active model lights by id (with the overrides of
    ``PathTrace.lights``), then the new world lights of ``PathTrace.lights`` in the given order, then the
    sampled emissive geoms by id, then the environment (last, when there is one). ``MAX_LIGHTS`` counts all.

    kind        (N,) int32, ``SPOT``, ``DIRECTIONAL``, ``POINT``, ``SPHERE``, ``RECT``, ``BOX``, ``SUN`` or
                ``ENVIRONMENT``.
    source      (N,) int32, the model light id of a model light, the geom id of an emitter, -1 for a new world
                light and for the environment.
    color       (N, 3) point and spot: intensity; directional and sun: irradiance; area: emitted radiance;
                environment: (1, 1, 1) (its radiance comes from the environment table).
    size        (N, 3) sphere radius in [0]; rectangle half sizes in [0], [1]; box half sizes; 0 otherwise.
    area        (N,) emitting area (sphere 4 pi r^2, rectangle 4 sx sy, box 8 (sx sy + sy sz + sz sx)); 0 for
                point, spot, directional, sun and environment lights.
    cos_cutoff  (N,) cosine of the spot cutoff angle (model and world lights), -1 for emitters and the
                environment.
    exponent    (N,) spot attenuation exponent (model and world lights), 0 for emitters and the environment.
    castshadow  (N,) bool, whether the light is shadowed (always True for the environment).
    geom_light  (ngeom,) int32, light index of a sampled emissive geom, -1 for every other geom. Emissive
                spheres, finite planes and boxes are sampled, except those with an emission texture or an alpha
                cutout (an alpha texture, or a constant alpha below the cutoff): light sampling would not see
                the texture or the holes, so only BSDF sampling finds them.
    cos_angle   (N,) cosine of the half angle of a sun's cone, 1 for every other light.
    fixed       (N,) bool, True for the new world lights of ``PathTrace.lights``, whose pose does not come
                from the model.
    fixed_pos   (N, 3) world position of fixed point and spot lights, 0 otherwise.
    fixed_axes  (N, 3, 3) world frame of fixed lights (column 2 is the direction a spot, directional or sun
                light points) and of the environment (its rotation about +z); 0 otherwise.
    """

    kind: np.ndarray
    source: np.ndarray
    color: np.ndarray
    size: np.ndarray
    area: np.ndarray
    cos_cutoff: np.ndarray
    exponent: np.ndarray
    castshadow: np.ndarray
    geom_light: np.ndarray
    cos_angle: np.ndarray
    fixed: np.ndarray
    fixed_pos: np.ndarray
    fixed_axes: np.ndarray


@dataclass(frozen=True, eq=False)
class Scene:
    """Tables of one model and one set of settings, built once on the host and shared by every device.

    Settings
        model, key (the hashable settings fields that shape the tables), settings (the ``PathTrace``),
        epsilon (absolute ray offset: ``settings.epsilon * max(extent, 1)``).
    Geoms
        visible (ngeom,) bool; primitives: tuple of (GeomType, int32 ids) for the visible plane, sphere,
        capsule, ellipsoid, cylinder and box geoms, in type order, ascending ids, non-empty groups only;
        geom_size (ngeom, 3); geom_type (ngeom,) int32.
    Mesh instances (visible mesh geoms, ascending id; tiles in the mesh frame, which is the geom frame)
        mesh_geoms (nmg,) int32; mesh_ids (nmg,) int32; mesh_aabb (nmg, 2, 3) local min and max, padded by
        epsilon; instance_start (nmg + 1,) int32 first instance tile of each instance; tile_instance (ninst,)
        int32 index into mesh_geoms; tile_table (ninst,) int32 index into the tile tables; tile_aabb
        (ninst, 2, 3) local min and max, padded by epsilon.
    Tile tables (one per tile of each mesh used)
        tile_coef (ntable, 10, 5 * TILE) ray/triangle coefficient columns of the tile's faces in tile order,
        zero columns for padding (they never hit); tile_face (ntable, TILE) int32 global face index, -1 for
        padding.
    Faces (global face index; faces of meshes no visible geom uses are zero)
        corner_vertex (nmeshface, 3, 3) local positions; corner_normal (nmeshface, 3, 3) unit smooth normals;
        corner_uv (nmeshface, 3, 2) texture coordinates (zero without them); face_tangent (nmeshface, 4):
        columns 0..2 the unit tangent of the face in the mesh frame, along increasing u (zero without texture
        coordinates or for degenerate texture coordinates), column 3 the handedness ``w`` of the texture
        coordinates (-1 where they are mirrored about the winding normal, +1 elsewhere); normal maps use the
        bitangent ``w (N x T)``.
    Materials (per geom)
        material (ngeom, 9) in ``MATERIAL`` order, linear base colour (model rgba decoded from sRGB);
        emission (ngeom, 3) linear radiance, emission strength included, before the emission texture;
        texture (ngeom,) int32 index into ``textures`` of the base colour slot (-1: none); texrepeat
        (ngeom, 2); texuniform (ngeom,) bool; textures: tuple of (H, W, 3) float32 images (colour slots
        decoded to linear, data slots raw, the alpha slot with its value in all three channels);
        alpha (ngeom,) opacity; alpha_cutoff (ngeom,) cutout threshold (0: none); cutout (ngeom,) bool,
        visible geoms with ``alpha_cutoff > 0``; normal_scale (ngeom,); emission_texture, roughness_texture,
        metallic_texture, normal_texture, alpha_texture: (ngeom,) int32 indices into ``textures`` of the
        other ``TEXTURE_SLOTS`` (-1: none).
    lights
        the ``Lights``.
    environment
        None, or the environment importance table
        (``pathtrace_environment.static.EnvironmentTable``) built from ``settings.environment``.
    """

    model: Any
    key: tuple
    settings: PathTrace
    epsilon: float
    visible: np.ndarray
    primitives: tuple
    geom_size: np.ndarray
    geom_type: np.ndarray
    mesh_geoms: np.ndarray
    mesh_ids: np.ndarray
    mesh_aabb: np.ndarray
    instance_start: np.ndarray
    tile_instance: np.ndarray
    tile_table: np.ndarray
    tile_aabb: np.ndarray
    tile_coef: np.ndarray
    tile_face: np.ndarray
    corner_vertex: np.ndarray
    corner_normal: np.ndarray
    corner_uv: np.ndarray
    material: np.ndarray
    emission: np.ndarray
    texture: np.ndarray
    texrepeat: np.ndarray
    texuniform: np.ndarray
    textures: tuple
    lights: Lights
    alpha: np.ndarray
    alpha_cutoff: np.ndarray
    cutout: np.ndarray
    normal_scale: np.ndarray
    emission_texture: np.ndarray
    roughness_texture: np.ndarray
    metallic_texture: np.ndarray
    normal_texture: np.ndarray
    alpha_texture: np.ndarray
    face_tangent: np.ndarray
    environment: Any
