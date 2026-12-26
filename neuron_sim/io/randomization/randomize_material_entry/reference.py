"""Install committed tables, then mix the active implicit contacts."""

import numpy as np

from neuron_sim.contact.core.contact_params import MIN_MU, make_contact_params
from neuron_sim.io.randomization.randomize_material_entry.static import BINDING, MATERIAL, topology
from neuron_sim.contact.material.material_override_step import reference as material_override_step


def run(model, data):
    source, group, slots, explicit = topology(model)
    ids = data.randomize_env_ids.view(np.uint32)
    record = {name: getattr(data, 'randomize_' + name) for name in MATERIAL}
    record.update(env_ids=ids, applied=np.ones(data.nenv, bool),
                  material_offset=np.empty((data.nenv, slots, 10), data.dtype))
    tables = material_override_step.run(model, record, env_ids=ids, group=group, geom_source=source,
                                        geom_material=np.zeros((model.ngeom, 2), data.dtype))
    result = {name: getattr(data, name).copy() for name in BINDING.writes}
    cand = data.contact_cand
    rows, columns = np.nonzero((cand >= 0) & (explicit[cand] < 0))
    first, second = make_contact_params(model).geom[cand[rows, columns]].T
    higher = model.geom_priority[first] > model.geom_priority[second]
    lower = model.geom_priority[first] < model.geom_priority[second]
    for field, target in zip(MATERIAL, BINDING.writes, strict=True):
        left, right = tables[field][rows, first], tables[field][rows, second]
        if field == 'geom_friction':
            if model.opt.fricmix == 1:
                mixed = np.sqrt(np.maximum(left, 0) * np.maximum(right, 0))
            else:
                mixed = (np.minimum if model.opt.fricmix == 2 else np.maximum)(left, right)
        else:
            mixed = (left + right) * .5
            if field == 'geom_solref':
                direct = (left[:, 0] <= 0) | (right[:, 0] <= 0)
                mixed[direct] = np.minimum(left[direct], right[direct])
        mixed[higher], mixed[lower] = left[higher], right[lower]
        if field == 'geom_friction':
            mixed = np.maximum(mixed[:, [0, 0, 1, 2, 2]], MIN_MU)
        result[target][rows, columns] = mixed
    return data.replace(**result)
