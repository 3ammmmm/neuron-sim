"""Frozen material parameters of the cloth step, without the kernel toolchain."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np



def bind_material(model, *, dt=1 / 60, damping=0., lame_lambda=1., lame_mu=1., wind=0., density=0.,
                  normal_coeff=1., tangent_coeff=0., bending_stiffness=1., crease=None, seam=None):
    """Check and freeze the shared material-order parameters; default creases are purely elastic.

    Returns ``(model, parameters)``, the read-only float32 parameters by name. ``kernel.bind`` wraps the
    same pair for the device launch; the reference step and the attach take the pair as it is.
    """
    from neuron_sim.errors import OptionsError

    values = dict(dt=dt, damping=damping, lame_lambda=lame_lambda, lame_mu=lame_mu, wind=wind,
                  density=density, normal_coeff=normal_coeff, tangent_coeff=tangent_coeff)
    bend = dict(yield_min=-np.pi, yield_max=np.pi, stiffness=bending_stiffness, damping=0.)
    stitch = dict(stiffness=1., damping=0., strength=1., rate=0., dt=dt, rest_gap=0.)
    for label, prefix, defaults, supplied in [('crease', 'hinge_', bend, crease), ('seam', 'seam_', stitch, seam)]:
        if supplied is not None:
            if not isinstance(supplied, Mapping):
                raise OptionsError(f'cloth Options.material: {label} is a mapping of parameter name to value, '
                                   f'got {type(supplied).__name__}')
            unknown = sorted(map(str, supplied.keys() - defaults.keys()))
            if unknown:
                raise OptionsError(f'cloth Options.material: {label} has unknown parameter {", ".join(unknown)} '
                                   f'(unknown {prefix}parameter); expected one of ' + ', '.join(defaults))
            defaults.update(supplied)
        values.update({prefix + name: value for name, value in defaults.items()})
    shapes = _shapes(model.binding.initial)
    frozen = {}
    for name, value in values.items():
        try:
            with np.errstate(over='ignore'):
                array = np.array(value, np.float32, copy=True)
        except (TypeError, ValueError, OverflowError):
            raise OptionsError(f'cloth Options.material: {name} must be a real number or array, '
                               f'got {value!r}') from None
        if not np.isfinite(array).all():
            raise OptionsError(f'cloth Options.material: {name} must be finite in float32 (the cloth precision), '
                               f'got {value!r}')
        target = shapes.get(name)
        if target is not None:
            try:
                np.broadcast_to(array, target)
            except ValueError:
                raise OptionsError(f'cloth Options.material: {name} has shape {array.shape}, expected a scalar or '
                                   f'one that broadcasts to {target}; got {value!r}') from None
        array.setflags(write=False)
        frozen[name] = array
    frozen['seam_coordinate'] = np.array(model.binding.coordinate, np.float32, copy=True)
    if not np.isfinite(frozen['seam_coordinate']).all():
        raise OptionsError('cloth Options.panel: seam_coordinate must be finite in float32 (the cloth precision); '
                           'the panel gives a seam coordinate that is not')
    frozen['seam_coordinate'].setflags(write=False)
    for name in ('dt', 'damping', 'lame_mu', 'density', 'normal_coeff', 'tangent_coeff', 'hinge_stiffness',
                 'hinge_damping', 'hinge_yield_max', 'seam_stiffness', 'seam_damping', 'seam_dt', 'seam_rate'):
        if (frozen[name] < 0).any():
            raise OptionsError(f'cloth Options.material: {name} must be nonnegative, got {values[name]!r}')
    if (frozen['hinge_yield_min'] > 0).any() or (frozen['seam_strength'] <= 0).any():
        raise OptionsError('cloth Options.material: crease yield_min must be at most 0 and seam strength '
                           f'positive, got yield_min={values["hinge_yield_min"]!r}, '
                           f'strength={values["seam_strength"]!r}')
    if (frozen['lame_lambda'] < -frozen['lame_mu']).any():
        raise OptionsError('cloth Options.material: lame_lambda must be at least -lame_mu (a nonnegative area '
                           f'modulus), got lame_lambda={values["lame_lambda"]!r}, lame_mu={values["lame_mu"]!r}')
    return model, MappingProxyType(frozen)


def _shapes(initial):
    """The shape each material parameter is broadcast to by the step: per node, per face, per hinge or per seam.
    Face, hinge and seam parameters of a mesh without faces, hinges or seams are not read and not checked."""
    nnode, nface = len(initial.mass), len(initial.faces)
    nhinge, nseam = len(initial.active), len(initial.seam_active)
    shapes = {'dt': (nnode,), 'damping': (nnode,)}
    if nface:
        shapes.update({name: (nface,) for name in ('lame_lambda', 'lame_mu', 'density', 'normal_coeff',
                                                   'tangent_coeff')}, wind=(nface, 3))
    if nhinge:
        shapes.update({'hinge_' + name: (nhinge,) for name in ('yield_min', 'yield_max', 'stiffness', 'damping')})
    if nseam:
        shapes.update({'seam_' + name: (nseam,) for name in ('stiffness', 'damping', 'strength', 'rate', 'dt')},
                      seam_rest_gap=(nseam, 3))
    return shapes
