"""Write one candidate per capsule–ellipsoid pair without compacting contacts."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid.static import BINDING
from neuron_sim.contact.narrowphase.capsule_ellipsoid_contacts import contacts
from neuron_sim.types import Data, Model

__all__ = ['BINDING', 'candidates', 'run']


def candidates(m: Model, d: Data) -> Data:
    model = m.cast(d.dtype)
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name != 'capsule_ellipsoid':
            continue
        capsule, ellipsoid = layout.pair_geom[family.pairs].T
        slots = family.slots
        params = make_contact_params(model)
        valid, dist, pos, frame = contacts(
            d.geom_xpos[:, capsule], d.geom_xmat[:, capsule], model.geom_size[capsule],
            d.geom_xpos[:, ellipsoid], d.geom_xmat[:, ellipsoid], model.geom_size[ellipsoid],
            params.margin[slots] + params.gap[slots], ccd_tolerance=model.opt.ccd_tolerance,
            ccd_iterations=model.opt.ccd_iterations,
        )
        cand_dist, cand_pos, cand_frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
        inactive = np.maximum(CONTACT_INACTIVE_DIST, params.includemargin[slots])
        cand_dist[:, slots] = np.where(valid, dist, inactive)
        cand_pos[:, slots], cand_frame[:, slots] = pos, frame
        return d.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)
    return d


run = candidates
