"""``double_contact_body_wrench`` for ``sim.query``: contact wrench on each body, each point of a pair kept apart."""

import numpy as np

from neuron_sim.contact.wiring import _state


def run(sim, device):
    """Return ``cfrc_ext`` ``(nenv, nbody, 6)``: world torque then force on each body about its root COM.

    Every contact slot with active rows contributes at its own point, after subtracting the state's
    ``contact_adhesion`` from its normal force; inactive rows count as zero. The unit has only a kernel:
    it runs on a Sim with device ``"simulator"`` or ``"trainium"`` and raises ``ops.DeviceUnavailable``
    on a reference Sim.
    """
    data = _state.raw(sim, 'efc_force', 'contact_friction', 'contact_adhesion', 'contact_frame', 'contact_pos',
                         'contact_geom', 'contact_cand', 'efc_active', 'subtree_com')
    nenv, slots = data['contact_cand'].shape
    ports = {
        'efc_force': data['efc_force'].astype(np.float32).reshape(nenv, -1, 1),
        'contact_friction': data['contact_friction'].astype(np.float32),
        'contact_adhesion': data['contact_adhesion'].astype(np.float32).reshape(nenv, slots, 1),
        'contact_frame': data['contact_frame'].astype(np.float32).reshape(nenv, slots, 9),
        'contact_pos': data['contact_pos'].astype(np.float32),
        'contact_geom': data['contact_geom'].astype(np.int32),
        'contact_cand': data['contact_cand'].astype(np.int32).reshape(nenv, slots, 1),
        'efc_active': data['efc_active'].astype(np.int32).reshape(nenv, -1, 1),
        'subtree_com': data['subtree_com'].astype(np.float32),
    }
    return _state.launch('double_contact_body_wrench', sim, device, ports)['cfrc_ext']
