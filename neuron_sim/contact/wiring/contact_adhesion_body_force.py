"""``contact_adhesion_body_force`` for ``sim.query``: net contact wrench on each body with adhesive pulls."""

import numpy as np

from neuron_sim.contact.wiring import _state, contact_without_force_rows


def run(sim, device, contact_adhesion=None):
    """Return ``cfrc_ext`` ``(nenv, nbody, 6)``: world torque then force on each body about its root COM.

    ``contact_adhesion`` is the ``(nenv, ncon_max)`` adhesive pull of each contact slot, subtracted
    from its normal force; the state's ``contact_adhesion`` when None. The slot and row ports are
    those of ``contact_without_force_rows``. The unit has only a kernel: it runs on a Sim with device
    ``"simulator"`` or ``"trainium"`` and raises ``ops.DeviceUnavailable`` on a reference Sim.
    """
    data = _state.raw(sim, 'subtree_com', 'contact_frame', 'contact_pos', 'contact_geom', 'contact_adhesion')
    nenv, slots = data['contact_geom'].shape[:2]
    pull = data['contact_adhesion'] if contact_adhesion is None else np.asarray(contact_adhesion)
    if pull.shape != (nenv, slots):
        raise ValueError(f'contact_adhesion must have shape {(nenv, slots)}, got {pull.shape}')
    ports = contact_without_force_rows.ports(sim)
    ports.update(subtree_com=data['subtree_com'].astype(np.float32),
                 contact_frame=data['contact_frame'].astype(np.float32).reshape(nenv, slots, 9),
                 contact_pos=data['contact_pos'].astype(np.float32),
                 contact_geom=data['contact_geom'].astype(np.int32),
                 contact_adhesion=pull.astype(np.float32).reshape(nenv, slots, 1))
    return _state.launch('contact_adhesion_body_force', sim, device, ports)['cfrc_ext']
