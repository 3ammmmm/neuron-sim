"""Binds the simulation's contact slots and fixed-slot constraint rows to the contact-only generalized force."""

import numpy as np

from neuron_sim import ops


def run(sim, contact_cand, contact_dim, efc_J, efc_force, device='reference'):
    """Generalized force ``J.T @ f`` of the contact rows alone, without equality, friction-loss or limit rows.

    The rows of each contact slot start at the slot's address in the model's fixed row layout. Returns
    ``efc_id`` (the owning contact slot of each row, -1 for other rows), ``efc_active`` and
    ``qfrc_constraint`` ``[nenv, nv]``. The operator has a kernel only: it runs on the simulator and on
    the chip, and a simulation on the reference device raises ``NotImplementedError``.
    """
    from neuron_sim.runtime.layout_constraint import make_constraint_layout

    if device == 'reference':
        raise NotImplementedError("mixed_contact_dim_force: no reference role; it runs on device 'simulator' "
                                  "or 'trainium', not on device 'reference'")
    nenv = len(efc_J)
    address = make_constraint_layout(sim._model).contact_efc_address
    kernel = ops.build('mixed_contact_dim_force', sim._model)
    result = ops.launch(kernel, device=device, contact_cand=contact_cand, contact_dim=contact_dim,
                        efc_address=np.broadcast_to(address, (nenv, len(address))).copy(),
                        efc_J=efc_J, efc_force=efc_force)
    return {'efc_id': result['efc_id'].reshape(nenv, -1),
            'efc_active': result['efc_active'].reshape(nenv, -1) != 0,
            'qfrc_constraint': result['qfrc_constraint'].reshape(nenv, -1)}
