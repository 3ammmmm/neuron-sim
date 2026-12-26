"""Install committed randomization material records into the material table attached with ``Options(material=...)``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.material.material_override_step.static import TABLES


def run(sim, device, table, record, env_ids, geom_source, group, geom_material, slot_material=None,
        slot_selected=None, restore=None):
    """Route ``record`` to the environments ``env_ids`` and return the tables of ``material_override_step``.

    ``table`` is the attached per-environment ``geom_material`` (nenv, ngeom, 2); ``env_ids`` are
    environment indices of this simulation that ``record['env_ids']`` holds; ``geom_source``,
    ``group``, ``slot_material``, ``slot_selected`` and ``restore`` are the operator's (``restore`` in
    ``env_ids`` order). ``geom_material`` (ngeom, 2) is the default table the operator restores to and
    uses for unmanaged geoms. On a model with decomposed meshes (``Options(nonconvex=...)``) ``ngeom`` is
    the number of convex pieces, so ``table``, ``geom_source`` and ``geom_material`` have one row per piece.

    The attached table is passed as the current state, so unselected managed geoms keep their
    values. The returned ``geom_material`` is the whole batch: the attached table with the rows of
    ``env_ids`` replaced by the operator's ``geom_material`` rows as it returns them, in the
    simulation's dtype; it is written back to the attached table. The other returned arrays are the
    operator's, in ``env_ids`` order. The simulation has no per-environment geom friction, solref or
    solimp: those tables are returned and not installed.

    The installed table is checked as ``Options(material=...)`` and ``Solver.write`` check it (finite,
    restitution in [0, 1], nonnegative minimum closing speed): a record or default table that would
    install a bad row raises ValueError naming the row, and nothing is written.
    """
    ids = sim._env_ids(env_ids)
    nenv = table.shape[0]
    dtype = np.asarray(record['geom_friction']).dtype
    current = {'env_ids': np.arange(nenv), 'geom_material': np.asarray(table, dtype)}
    for name in TABLES:
        if name != 'geom_material':
            base = np.asarray(getattr(sim._model, name), dtype)
            current[name] = np.ascontiguousarray(np.broadcast_to(base, (nenv, *base.shape)))
    result = dict(ops.run('material_override_step', sim._model, record, env_ids=ids, geom_source=geom_source,
                          group=group, geom_material=geom_material, slot_material=slot_material,
                          slot_selected=slot_selected, current=current, restore=restore, device=device))
    installed = table.copy()
    installed[ids] = np.asarray(result['geom_material'], table.dtype)
    from neuron_sim.contact.solver import _check_material

    _check_material(installed, 'contact tool material_override_step: geom_material')
    result['geom_material'] = installed
    return result
