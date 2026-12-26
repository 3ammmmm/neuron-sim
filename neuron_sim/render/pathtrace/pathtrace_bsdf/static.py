"""Bindings, the GGX roughness floor and the result types of the path tracer's surface scattering.

Inputs per ray (every array has the leading shape ``(nenv, nray)``):

- ``material (..., 9)``: one material row in the ``MATERIAL`` column order of ``pathtrace_scene``
  (red, green, blue, metallic, roughness, specular, transmission, ior, transmission_roughness), with any texture
  already applied. A ``transmission_roughness`` of 0 makes the glass lobe smooth (a delta lobe); above 0 it is a
  rough GGX dielectric.
- ``normal (..., 3)``: the unit outward shading normal. Reflection is two-sided: the lobes use the normal
  flipped to the side of ``wo``.
- ``wo (..., 3)``: the unit direction toward the previous path vertex (away from the surface).
- ``wi (..., 3)``: the unit direction toward the next vertex or the light (``EVALUATE``).
- ``u (..., 4)``: the four ``BLOCK_BSDF`` uniforms (``SAMPLE``): u0 picks the lobe, u1 and u2 the direction
  (u1 also picks reflection or refraction on smooth glass; on rough glass u0, rescaled inside the glass
  interval, picks it), u3 is left for Russian roulette.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

EVALUATE = Binding('pathtrace_bsdf', ('material', 'normal', 'wo', 'wi'), ('value', 'pdf'))
SAMPLE = Binding('pathtrace_bsdf_sample', ('material', 'normal', 'wo', 'u'),
                 ('wi', 'weight', 'pdf', 'delta', 'transmit'))

# Smallest GGX alpha (alpha = roughness^2, and transmission_roughness^2 for rough glass): keeps the distribution
# finite for a roughness of 0.
ALPHA_MIN = 0.01


class BsdfValue(NamedTuple):
    """The surface response for one pair of directions.

    ``value (..., 3)``: ``f |cos_i|``, the scattered radiance factor including the cosine at ``wi``.
    ``pdf (...)``: the solid-angle density with which ``sample`` produces ``wi`` (its non-delta part). Only rough
    glass gives non-zero values for a ``wi`` on the other side of the surface from ``wo``.
    """

    value: np.ndarray
    pdf: np.ndarray


class BsdfSample(NamedTuple):
    """One sampled scattering direction.

    ``wi (..., 3)``: the unit scattered direction. ``weight (..., 3)``: ``f |cos_i| / pdf``, the factor the
    path throughput is multiplied by. ``pdf (...)``: the solid-angle density of ``wi``, 0 for a delta
    (smooth glass) lobe. ``delta (...)``: True for the smooth glass lobe (rough glass is not a delta lobe).
    ``transmit (...)``: True when ``wi`` passed through the surface (refraction on smooth or rough glass).
    """

    wi: np.ndarray
    weight: np.ndarray
    pdf: np.ndarray
    delta: np.ndarray
    transmit: np.ndarray
