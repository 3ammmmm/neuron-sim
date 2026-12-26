"""Binding and result of the path tracer's primitive hit stage.

``PrimitiveHit`` holds, per ray of a ``(nenv, nray)`` batch:

    t       (nenv, nray) distance along the ray to the nearest accepted hit, ``MISS`` when there is none.
    geomid  (nenv, nray) int32 id of the geom hit, -1 for a miss.
    normal  (nenv, nray, 3) unit outward geometric normal in world space, 0 for a miss.
    uv      (nenv, nray, 2) planes: the hit point's local x and y in world units; other geoms and misses: 0.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding('pathtrace_primitive_hit', ('geom_xpos', 'geom_xmat', 'ray_pnt', 'ray_vec', 't_max'),
                  ('t', 'geomid', 'normal', 'uv'))


class PrimitiveHit(NamedTuple):
    """Nearest primitive hit per ray; see the module docstring for the fields."""

    t: np.ndarray
    geomid: np.ndarray
    normal: np.ndarray
    uv: np.ndarray
