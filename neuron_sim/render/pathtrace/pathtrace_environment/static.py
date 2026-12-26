"""Bindings and the importance table of the environment light of the path tracer.

``SAMPLE`` names the input and outputs of ``sample``: two uniforms per ray in; a world direction, the radiance the
environment sends back along it and the solid-angle pdf of the sample out. ``EVALUATE`` names those of
``evaluate``: a world direction in; its radiance and the pdf with which ``sample`` would have produced it out.

``EnvironmentTable`` is the table ``host.table`` builds once per environment setting. The image is
equirectangular: row 0 looks straight up (+z of the environment frame), column 0 looks along ``phi = -pi``. Every
image has at least ``MIN_ROWS`` rows and ``MIN_COLS`` columns, so the tables resolve the ``sin(theta)`` weight of
the sphere even for a constant colour.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

SAMPLE = Binding('pathtrace_environment', ('u',), ('direction', 'radiance', 'pdf'))
EVALUATE = Binding('pathtrace_environment_eval', ('direction',), ('radiance', 'pdf'))

MIN_ROWS = 32
MIN_COLS = 64


class EnvironmentTable(NamedTuple):
    """Radiance image and importance tables of an environment light (``H`` rows, ``W`` columns).

    image    (H, W, 3) float32 linear radiance, the colour and the strength multiplied in.
    axes     (3, 3) float64; its columns are the axes of the environment frame in world space (``R_z(rotation)``).
             A world direction ``d`` is looked up at ``axes.T @ d``.
    row_cdf  (H + 1,) float64 cumulative probability of the rows, 0 first and exactly 1 last.
    col_cdf  (H, W + 1) float64 cumulative probability of the columns inside each row, 0 first and exactly 1 last.
    density  (H, W) float64 piecewise-constant density over the unit square ``(u, v)``, mean 1: the probability of
             a texel times ``H * W``.
    """

    image: np.ndarray
    axes: np.ndarray
    row_cdf: np.ndarray
    col_cdf: np.ndarray
    density: np.ndarray
