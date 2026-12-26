"""Shared declarations for lighting an existing pinhole raster frame."""

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding(
    segment="render_light_step",
    reads=("cam_xpos", "cam_xmat", "light_xpos", "light_xdir", "raster_depth", "raster_geomid", "raster_normal"),
    writes=("raster_rgb",),
)

LIGHT_FIELDS = (
    "light_type", "light_active", "light_diffuse", "light_specular",
    "light_attenuation", "light_cutoff", "light_exponent",
)
MODEL_FIELDS = (
    *LIGHT_FIELDS, "light_ambient", "cam_resolution", "cam_fovy", "cam_projection",
    "geom_matid", "geom_rgba", "mat_rgba", "mat_specular", "mat_shininess",
)


def materials(m):
    """Read-only per-geom RGB, specular and shininess, with a final miss row.

    As in MuJoCo visualization, non-default geom RGBA overrides material
    color but not its highlight coefficients. Bare geoms use mjvGeom defaults.
    """
    def build():
        rgb = np.zeros((m.ngeom + 1, 3), dtype=m.dtype)
        rgb[:-1] = m.geom_rgba[:, :3]
        specular = np.full(m.ngeom + 1, 0.5, dtype=m.dtype)
        shininess = specular.copy()
        assigned = np.flatnonzero(m.geom_matid >= 0)
        ids = m.geom_matid[assigned]
        specular[assigned] = m.mat_specular[ids]
        shininess[assigned] = m.mat_shininess[ids]
        default = np.all(m.geom_rgba[assigned] == (0.5, 0.5, 0.5, 1), axis=1)
        rgb[assigned[default]] = m.mat_rgba[ids[default], :3]
        specular[-1] = shininess[-1] = 0
        for field in (rgb, specular, shininess):
            field.setflags(write=False)
        return rgb, specular, shininess

    return m.cache("render_light_step.materials", build)
