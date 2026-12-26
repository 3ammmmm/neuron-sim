"""Candidate-only cylinder pairs for standalone and fused contact assembly."""

import nki

from neuron_sim.contact.narrowphase import legacy_cylinder_pair as _legacy_cylinder_pair
from neuron_sim.contact.narrowphase.native_cylinder_pair import kernel as _native_cylinder_pair
from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
from neuron_sim.contact.narrowphase.narrowphase_cylinder_cylinder.static import BINDING

_FAMILY = BINDING.segment.removeprefix('narrowphase_')


def emit(cx, model, constants=None):
    return dispatch.emit(cx, model, _FAMILY)


def execute_ops(slots, ops):
    """Assembly keeps the emitted region, not emit's model-specific return value."""
    for instruction in ops:
        if instruction[0] == 'mpr_loop':
            return _legacy_cylinder_pair.execute_ops(slots, ops)
    return _native_cylinder_pair.execute_ops(slots, ops)


def build(m, G=1):
    kernel = dispatch.build(m, G, family=_FAMILY)
    if not isinstance(kernel.function, nki.Kernel):
        raise TypeError(f'{BINDING.segment} requires a compiled NKI entry')
    return kernel


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
