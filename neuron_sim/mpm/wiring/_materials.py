"""Material tables of the Maxwell stress models, laid out one row per particle.

The Maxwell operators index common material tables with an integer material per particle. The
frame carries ``lame_lambda`` and ``shear_modulus`` per particle, so the glue gives each particle
its own row: the material index becomes the particle's flat position, the frame's moduli are the
rows of the Lamé tables, and each constant table (one row per material) is gathered at the
particle's ``material_id``. When every table is shared (none has the material axis), the one row
serves every material, so any particle with a material_id of 0 or more is in range. Otherwise a
particle whose material has no row is passed as not valid, as the operator treats a material outside
its tables.
"""

import numpy as np

__all__ = ['rows']


def rows(material_id, valid, particle, tables):
    """Return ``(index, valid, particle_rows, table_rows)`` for a call with one table row per particle.

    material_id, valid   (nenv, nparticle) ints and bools
    particle             per-particle frame arrays (nenv, nparticle, ...), flattened to rows
    tables               ``(value, ndim)`` pairs: constant material tables of ``ndim`` axes with the
                         material axis first; a value with fewer axes is one row shared by every
                         material. The material count is the longest table; shorter ones broadcast.
                         When no table has the material axis, every material ``>= 0`` uses row 0.
    """
    shape = material_id.shape
    count = int(np.prod(shape))
    index = np.arange(count, dtype=np.int64).reshape(shape)
    values = []
    shared = True
    for value, ndim in tables:
        value = np.asarray(value)
        shared = shared and value.ndim < ndim
        while value.ndim < ndim:
            value = value[None]
        values.append(value)
    nmaterial = max((len(value) for value in values), default=1)
    if shared:
        grouped = material_id >= 0
        group = np.zeros(count, dtype=np.int64)
    else:
        grouped = (material_id >= 0) & (material_id < nmaterial)
        group = np.where(grouped, material_id, 0).reshape(count)
    table_rows = tuple(np.broadcast_to(value, (nmaterial, *value.shape[1:]))[group] for value in values)
    particle_rows = tuple(np.asarray(value).reshape(count, *np.shape(value)[2:]) for value in particle)
    return index, valid & grouped, particle_rows, table_rows
