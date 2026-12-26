"""``contact_without_force_rows`` for ``sim.query``: contact-frame loads of every slot, detected rowless slots kept."""

import numpy as np

from neuron_sim.contact.wiring import _state


def ports(sim):
    """Return the slot and row ports of the current state, each ``(nenv, rows, width)``.

    ``efc_address`` is the static first row of each slot where that row is active in the
    environment, else ``-1``; ``efc_force`` is zero on inactive rows.
    """
    data = sim.read('contact_cand', 'contact_dim', 'contact_friction', 'efc_active', 'efc_force')
    nenv, slots = data['contact_cand'].shape
    active = data['efc_active'].astype(bool)
    address = _state.efc_address(sim)[..., 0]
    live = np.zeros(address.shape, bool)
    if active.shape[1]:
        live = (address >= 0) & np.take_along_axis(active, np.maximum(address, 0), axis=1)
    return {
        'contact_cand': data['contact_cand'].astype(np.int32).reshape(nenv, slots, 1),
        'efc_address': np.where(live, address, -1).astype(np.int32).reshape(nenv, slots, 1),
        'contact_dim': data['contact_dim'].astype(np.int32).reshape(nenv, slots, 1),
        'contact_friction': data['contact_friction'].astype(np.float32).reshape(nenv, slots, 5),
        'efc_force': np.where(active, data['efc_force'], 0).astype(np.float32).reshape(nenv, -1, 1),
    }


def run(sim, device):
    """Decode the solved rows of every contact slot of the current state.

    Returns ``geometry_valid`` ``(nenv, ncon_max, 1)``, ``row_index`` and ``row_valid``
    ``(nenv, ncon_max, width)`` (``width`` 10 with pyramidal cones, else 6) and ``contact_force``
    ``(nenv, ncon_max, 6)`` force then torque in ``contact_frame`` axes, zero where the slot has no
    active rows. The unit has only a kernel: it runs on a Sim with device ``"simulator"`` or
    ``"trainium"`` and raises ``ops.DeviceUnavailable`` on a reference Sim.
    """
    return _state.launch('contact_without_force_rows', sim, device, ports(sim))
