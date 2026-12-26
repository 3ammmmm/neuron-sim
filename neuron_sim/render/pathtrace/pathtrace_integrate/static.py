"""Bindings and the result type of the path-tracing integrator steps.

All three steps work per ray on batches ``(nenv, nray, ...)``:

    EMISSION  radiance += throughput * weight * (emitted light on a hit, background on a miss)
    DIRECT    radiance += throughput * weight * bsdf value * light radiance / light pdf
    ADVANCE   throughput *= BSDF weight, Russian roulette, next ray origin and direction

The kernels take the boolean inputs as float32 0/1 lanes; the ``out_<name>`` fields of a kernel context hold the
writes.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

EMISSION = Binding('pathtrace_emission',
                   ('throughput', 'radiance', 'hit', 'emitted', 'bsdf_pdf', 'delta', 'light_pdf', 'valid'),
                   ('radiance',))

DIRECT = Binding('pathtrace_direct',
                 ('throughput', 'radiance', 'unoccluded', 'light_radiance', 'light_pdf', 'light_delta', 'bsdf_value',
                  'bsdf_pdf', 'valid'),
                 ('radiance',))

ADVANCE = Binding('pathtrace_advance',
                  ('throughput', 'position', 'normal', 'wi', 'weight', 'pdf', 'delta', 'hit', 'rr', 'valid'),
                  ('throughput', 'origin', 'direction', 'pdf', 'delta', 'alive'))


class PathUpdate(NamedTuple):
    """The state of every path after one scattering event; lanes that are not alive are all zero.

    throughput  ``(nenv, nray, 3)`` path weight after the BSDF weight and the Russian roulette correction.
    origin      ``(nenv, nray, 3)`` next ray origin, moved off the surface to the side the ray leaves.
    direction   ``(nenv, nray, 3)`` next ray direction (the sampled ``wi``).
    pdf         ``(nenv, nray)`` solid-angle pdf of the sampled direction (0 for a delta lobe).
    delta       ``(nenv, nray)`` bool, the direction came from a delta lobe.
    alive       ``(nenv, nray)`` bool, the path continues.
    """

    throughput: np.ndarray
    origin: np.ndarray
    direction: np.ndarray
    pdf: np.ndarray
    delta: np.ndarray
    alive: np.ndarray
