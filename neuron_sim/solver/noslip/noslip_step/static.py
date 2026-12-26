"""Post-solve force blocks in constraint layout order."""

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding, ConeType

STAGES = ('mj_forward',)
BINDING = Binding('noslip_step', ('M', 'qLD', 'qLDiagInv', 'qacc_smooth', 'efc_J', 'efc_D', 'efc_aref',
                                  'efc_active', 'efc_frictionloss', 'contact_friction', 'efc_force',
                                  'qfrc_constraint', 'qacc', 'solver_niter'),
                  ('efc_force', 'qfrc_constraint', 'qacc', 'solver_niter'))


def friction_blocks(model):
    """Yield (variable rows, elliptic normal row, contact slot); dry friction has no slot."""
    layout = make_constraint_layout(model)
    for row in range(layout.ne, layout.ne + layout.nf):
        yield slice(row, row + 1), None, None
    dims = make_contact_layout(model).contact_dim
    for slot, address in enumerate(layout.contact_efc_address):
        dim = dims[slot]
        if address < 0 or dim == 1:
            continue
        if model.opt.cone == ConeType.PYRAMIDAL:
            for row in range(address, address + 2 * (dim - 1), 2):
                yield slice(row, row + 2), None, slot
        else:
            yield slice(address + 1, address + dim), address, slot
