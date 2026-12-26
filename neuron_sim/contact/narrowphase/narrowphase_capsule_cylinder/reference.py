"""Expose candidates to assembly and preserve the standalone compacting entry."""

from neuron_sim.contact.narrowphase.narrowphase_capsule_cylinder.static import BINDING as BINDING
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.narrowphase.narrowphase_sdf.reference import capsule_cylinder as candidates
from neuron_sim.types import Data, Model


def run(m: Model, d: Data) -> Data:
    result = candidates(m, d)
    return d if result is d else _contact_compact.compact(m.cast(d.dtype), result)
