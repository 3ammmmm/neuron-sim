"""Current-frame material commit and optional contact response after soft assembly."""

import numpy as np

from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.material.contact_material_step import reference as contact_material_step
from neuron_sim.contact.material.material_response_step.static import BINDING, destinations, rule
from neuron_sim.types import Data, Model


def run(model: Model, data: Data) -> Data:
    """Commit slot values, retaining the original contact identity and soft parameters."""
    mix = rule(model)
    if mix is None:
        return data
    material = contact_material_step.run(model, data, geom_material=data.geom_material, restitution_rule=mix)
    return data.replace(**{name: material[name] for name in BINDING.writes})


def apply_response(model: Model, data: Data) -> Data:
    """Enforce v_n + dt * a_n >= target only for positive same-frame targets.

    Opposite pyramid edges share their mean normal acceleration. Raising both
    by the same deficit preserves the signed tangential response.
    """
    if rule(model) is None:
        return data
    rows, slots, partner = destinations(model)
    target = data.restitution_target[:, slots]
    active = data.efc_active[:, rows] & (target > 0)
    if not active.any():
        return data
    soft = data.efc_aref[:, rows]
    normal = .5 * soft + .5 * data.efc_aref[:, partner]
    required = (target - data.normal_velocity[:, slots]) / data.dtype.type(model.opt.timestep)
    aref = data.efc_aref.copy()
    aref[:, rows] = np.where(active & (required > normal), required + (soft - normal), soft)
    return data.replace(efc_aref=aref)


def assemble(model: Model, data: Data) -> Data:
    """Refresh material once, build unmodified soft rows, then consume the speed floor."""
    return apply_response(model, constraint_assemble.run(model, run(model, data)))
