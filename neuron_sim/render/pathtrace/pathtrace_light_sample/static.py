"""Bindings and the result type of next-event light sampling in the path tracer.

``BINDING`` names the inputs and outputs of ``light_sample``: the light frames of the batch, the shading point,
its geometric normal and the four ``BLOCK_LIGHT`` uniforms in, one shadow ray and the light's contribution out.
``PDF`` names those of ``light_pdf``, the solid-angle density with which ``light_sample`` would pick a given
point on an emissive geom. ``MISS_LIGHT`` names those of ``light_miss``: the light frames, the direction of a ray
that left the scene, the pdf of the scattering that sent it and whether that scattering was a delta lobe in; the
radiance the ray brings back (environment, suns or background, weighted by multiple importance sampling) out.
``LightSample`` holds the outputs of ``light_sample`` in ``BINDING.writes`` order.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding('pathtrace_light_sample', ('light_pos', 'light_axes', 'position', 'normal', 'u'),
                  ('origin', 'direction', 'distance', 'radiance', 'pdf', 'delta', 'castshadow'))
PDF = Binding('pathtrace_light_pdf', ('light_pos', 'light_axes', 'origin', 'position', 'normal', 'light'), ('pdf',))
MISS_LIGHT = Binding('pathtrace_light_miss', ('light_pos', 'light_axes', 'direction', 'bsdf_pdf', 'delta'),
                     ('radiance',))


class LightSample(NamedTuple):
    """One light sample per ray, arrays over ``(nenv, nray)``.

    origin      (..., 3) start of the shadow ray, moved off the surface to the side of the light.
    direction   (..., 3) unit direction from the shading point toward the sampled light point.
    distance    (...) length of the shadow ray (its ``t_max``), shortened by twice the ray offset so the ray
                stops before the light; ``MISS`` for directional lights, suns, the environment and on invalid
                lanes.
    radiance    (..., 3) arriving radiance (area lights, suns, the environment) or irradiance (point, spot,
                directional lights) of the sample, before the light choice and the pdf are divided out.
    pdf         (...) solid-angle density of the sample including the light choice probability; for point,
                spot and directional lights the light choice probability alone. 0 for a zero contribution.
    delta       (...) bool, True for point, spot and directional lights (no surface to hit); False for suns
                and the environment, which are sampled over solid angle.
    castshadow  (...) bool, whether the light is shadowed, so whether the shadow ray must be traced.
    """

    origin: np.ndarray
    direction: np.ndarray
    distance: np.ndarray
    radiance: np.ndarray
    pdf: np.ndarray
    delta: np.ndarray
    castshadow: np.ndarray
