"""Mass properties for resolved USD collision primitives, without scene traversal."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_compound_mass",
    summary="Mass, center of mass and inertia of one body from resolved USD collision primitives.",
    reference=(),
    kernel=(),
    static=(),
    host=("LocalPose", "UsdBody", "UsdShape", "CompoundMass", "load_usd_compound_mass"),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class LocalPose:
    """Child to parent: rotation @ point + translation, in stage units."""

    translation: ArrayLike = (0, 0, 0)
    rotation: ArrayLike = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@dataclass(frozen=True, eq=False)
class UsdBody:
    """Resolved MassAPI values. principal_axes maps principal axes into body axes."""

    mass: float | None = None
    density: float | None = None
    center_of_mass: ArrayLike | None = None
    diagonal_inertia: ArrayLike | None = None
    principal_axes: ArrayLike | None = None


@dataclass(frozen=True, eq=False)
class UsdShape:
    """Centered solid with dimensions (r,), full (x,y,z) or (r,full height).

    poses run outermost to innermost, including the shape pose. Bake scale
    into dimensions before loading; material_density is the resolved binding.
    """

    path: str
    kind: str
    dimensions: ArrayLike
    poses: tuple[LocalPose, ...] = ()
    mass: float | None = None
    density: float | None = None
    material_density: float | None = None
    axis: str = 'Z'


@dataclass(frozen=True, eq=False)
class CompoundMass:
    """SI mass, body-local COM and full inertia about that COM in body axes."""

    body_mass: np.floating
    body_ipos: np.ndarray
    body_inertia: np.ndarray
    mass_source: str
    center_source: str
    inertia_source: str
    shape_sources: tuple[tuple[str, str], ...]


def _real(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in 'iuf':
        raise ValueError(f'{name}: expected real values of shape {shape}')
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f'{name}: nonfinite value')
    return array


def _amount(value, name):
    if value is None:
        return 0.0
    number = float(_real(value, (), name))
    if number < 0:
        raise ValueError(f'{name}: negative value')
    return number


def _rotation(value, name):
    matrix = _real(value, (3, 3), name)
    if np.max(np.abs(matrix.T @ matrix - np.eye(3))) > 16 * np.finfo(np.float32).eps or np.linalg.det(matrix) <= 0:
        raise ValueError(f'{name}: expected a proper rotation')
    return matrix


def _solid(shape):
    kind = shape.kind
    count = {'sphere': 1, 'box': 3, 'cylinder': 2}.get(kind)
    if count is None:
        raise NotImplementedError(f'{shape.path}: cannot integrate {kind}')
    size = _real(shape.dimensions, (count,), f'{shape.path} dimensions')
    if np.any(size <= 0):
        raise ValueError(f'{shape.path}: dimensions must be positive')
    if kind == 'sphere':
        radius, = size
        return 4 * np.pi / 3 * radius**3, np.full(3, 0.4 * radius**2)
    if kind == 'box':
        squared = size**2
        return size.prod(), (np.roll(squared, 1) + np.roll(squared, 2)) / 12
    radius, height = size
    if shape.axis not in ('X', 'Y', 'Z'):
        raise ValueError(f'{shape.path}: invalid cylinder axis')
    moments = np.full(3, (3 * radius**2 + height**2) / 12)
    moments['XYZ'.index(shape.axis)] = radius**2 / 2
    return np.pi * radius**2 * height, moments


def _part(shape, inherited):
    volume, moments = _solid(shape)
    if not np.isfinite(volume) or volume <= 0 or np.any(moments <= 0):
        raise ValueError(f'{shape.path}: invalid volume or moments')
    center, frame = np.zeros(3), np.eye(3)
    for pose in shape.poses:
        if not isinstance(pose, LocalPose):
            raise ValueError(f'{shape.path}: invalid local pose')
        center += frame @ _real(pose.translation, (3,), f'{shape.path} translation')
        frame = frame @ _rotation(pose.rotation, f'{shape.path} rotation')
    sources = (
        ('shape.mass', _amount(shape.mass, f'{shape.path} mass')),
        ('shape.density', _amount(shape.density, f'{shape.path} density')),
        ('body.density', inherited),
        ('material.density', _amount(shape.material_density, f'{shape.path} material density')),
    )
    source, value = next((entry for entry in sources if entry[1]), ('volume', 1.0))
    weight = value if source == 'shape.mass' else value * volume
    return weight, center, (frame * moments) @ frame.T, source


def load_usd_compound_mass(body: UsdBody, shapes, *, meters_per_unit=1.0, kilograms_per_unit=1.0,
                           dtype=np.float64) -> CompoundMass:
    """Integrate one body in stage units, then convert to SI and output dtype.

    Inputs are resolved records, not raw schema defaults. Supply stage metrics
    explicitly for non-SI stages; density is stage mass / stage length cubed.
    None or zero mass/density is unauthored. Shape mass beats shape density,
    inherited body density, then material density. Body mass overrides the
    sum while preserving relative weights; with no weights it distributes by
    volume. Mixed missing weights are ambiguous. Overlaps count additively.

    An authored center sets the reference for transport. Authored principal
    moments replace the resulting tensor, without mass rescaling. A complete
    body override needs no geometry and bypasses shape integration entirely.
    Unsupported solids otherwise raise NotImplementedError, bad data ValueError.
    Host integration uses float64; dtype selects float32 or float64 storage.
    """
    if not isinstance(body, UsdBody) or dtype not in (np.float32, np.float64):
        raise ValueError('expected UsdBody and float32 or float64 dtype')
    length = _amount(meters_per_unit, 'meters_per_unit')
    unit = _amount(kilograms_per_unit, 'kilograms_per_unit')
    if not length or not unit:
        raise ValueError('stage units must be positive')
    mass = _amount(body.mass, 'body.mass')
    density = _amount(body.density, 'body.density')
    center = inertia = None
    if body.center_of_mass is not None:
        center = _real(body.center_of_mass, (3,), 'body.center_of_mass')
    if body.diagonal_inertia is not None:
        moments = _real(body.diagonal_inertia, (3,), 'body.diagonal_inertia')
        if np.any(moments <= 0) or 2 * moments.max() > moments.sum():
            raise ValueError('unrealizable body.diagonal_inertia')
        inertia = np.diag(moments)
    if body.principal_axes is not None:
        if inertia is None:
            raise ValueError('principal_axes requires diagonal_inertia')
        axes = _rotation(body.principal_axes, 'body.principal_axes')
        inertia = axes @ inertia @ axes.T

    sources = []
    if not mass or center is None or inertia is None:
        parts = []
        paths = set()
        for shape in shapes:
            if not isinstance(shape, UsdShape) or not isinstance(shape.path, str) or not shape.path:
                raise ValueError('expected UsdShape with a path')
            if shape.path in paths:
                raise ValueError(f'duplicate shape: {shape.path}')
            paths.add(shape.path)
            weight, position, tensor, source = _part(shape, density)
            sources.append((shape.path, source))
            parts.append((weight, position, tensor))
        if not parts:
            raise ValueError('missing shapes for incomplete body properties')
        if not mass or any(source != 'volume' for _, source in sources):
            for path, source in sources:
                if source == 'volume':
                    raise ValueError(f'{path}: missing mass or density')
        total = sum(weight for weight, _, _ in parts)
        if not np.isfinite(total) or total <= 0:
            raise ValueError('invalid total mass')
        origin = parts[0][1] if center is None else center
        relative_center = np.zeros(3)
        if center is None:
            relative_center = sum((weight / total) * (position - origin) for weight, position, _ in parts)
            center = origin + relative_center
        mass = mass or total
        if inertia is None:
            inertia = np.zeros((3, 3))
            for weight, position, tensor in parts:
                offset = (position - origin) - relative_center
                cross = np.cross(offset, np.eye(3))
                shift = cross.T @ cross
                inertia += (weight / total * mass) * (tensor + shift)

    with np.errstate(over='ignore', invalid='ignore'):
        result_mass = np.dtype(dtype).type(mass * unit)
        result_center = (center * length).astype(dtype)
        result_tensor = (inertia * unit * length * length).astype(dtype)
    if not np.isfinite(result_mass) or result_mass <= 0 or not np.isfinite(result_center).all():
        raise ValueError('invalid SI mass or center')
    if not np.isfinite(result_tensor).all() or np.any(result_tensor.diagonal() <= 0):
        raise ValueError('invalid SI inertia')
    return CompoundMass(result_mass, result_center, result_tensor,
                        'body.mass' if body.mass else 'shapes',
                        'body.center_of_mass' if body.center_of_mass is not None else 'shapes',
                        'body.diagonal_inertia' if body.diagonal_inertia is not None else 'shapes',
                        tuple(sources))
