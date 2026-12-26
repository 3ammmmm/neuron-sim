"""``resident_contact_origin`` for ``sim.query``: the geom pair and candidate that produced each contact slot."""

import numpy as np

from neuron_sim.contact.wiring import _state, nonconvex_mesh


def run(sim, device):
    """Decode the provenance of every contact slot of the current state.

    Returns ``origin_geom`` ``(nenv, ncon_max, 2)``, ``origin_pair``, ``origin_local``,
    ``origin_cand`` and ``origin_valid`` ``(nenv, ncon_max)`` (``-1`` and ``0`` on empty or
    inconsistent slots) and ``origin_count`` ``(nenv,)``, all int32. A model without contact slots
    returns ``origin_count`` only. The unit has only a kernel: it runs on a Sim with device
    ``"simulator"`` or ``"trainium"`` and raises ``ops.DeviceUnavailable`` on a reference Sim.

    ``origin_geom`` names MJCF geom ids, as ``sim.read('contact_geom')`` does: on a Sim with decomposed
    meshes the piece ids of the contact layout are mapped to their source geoms (``-1`` stays ``-1``).
    ``origin_pair``, ``origin_local`` and ``origin_cand`` index the model's contact layout as they are.
    """
    data = sim.read('ncon', 'contact_cand')
    nenv, slots = data['contact_cand'].shape
    ports = {'ncon': data['ncon'].astype(np.int32).reshape(nenv, 1, 1),
             'contact_cand': data['contact_cand'].astype(np.int32).reshape(nenv, slots, 1)}
    outputs = _state.launch('resident_contact_origin', sim, device, ports, forward=False)
    result = {name: values if name == 'origin_geom' else values[:, 0, 0] if name == 'origin_count' else values[..., 0]
              for name, values in outputs.items()}
    if 'origin_geom' in result:
        result['origin_geom'] = nonconvex_mesh.source_geoms(sim._model, result['origin_geom'])
    return result
