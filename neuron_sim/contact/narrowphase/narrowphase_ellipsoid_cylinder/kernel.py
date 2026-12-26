"""Standalone ellipsoid_cylinder segment using the shared candidate emitter."""

import nki

from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder.static import BINDING

_FAMILY = BINDING.segment.removeprefix('narrowphase_')


def emit(cx, model, constants=None):
    return dispatch.emit(cx, model, _FAMILY)


def build(m, G=1):
    kernel = dispatch.build(m, G, family=_FAMILY)
    if not isinstance(kernel.function, nki.Kernel):
        raise TypeError(f'{BINDING.segment} requires a compiled NKI entry')
    return kernel


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
