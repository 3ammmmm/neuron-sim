"""Layout conversions shared by the contact option-table glue.

:func:`raw` reads fields as the step stores them, :func:`batch` gives NumPy references a host batch of
named simulation fields, :func:`local_force` decodes the solved constraint rows into contact-frame loads
per slot with ``contact_force``, :func:`efc_address` gives kernels the static first row of each contact
slot as a per-environment port, and :func:`launch` builds a kernel that has no array-level entry for the simulation's model and
runs it port by port.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout_constraint import make_constraint_layout


def raw(sim, *names):
    """Return copies of the named fields of every environment, as the step stores them.

    This is ``sim.read`` without its user-facing id mapping: ``contact_geom`` keeps the model (piece)
    geom ids that model tables such as ``geom_bodyid`` are indexed by, also on a Sim with decomposed
    meshes, where ``sim.read`` reports MJCF geom ids.
    """
    ids = np.arange(sim._data.nenv)
    adapter = getattr(sim, '_adapter', None)
    if adapter:
        return {name: adapter.read(sim._data, name, ids, sim._recorder) for name in names}
    return {name: getattr(sim._data, name).copy() for name in names}


def batch(sim, *names):
    """Return the named simulation fields as one host batch with ``nenv`` and ``dtype``.

    The arrays are copies read with :func:`raw` on every device, so ``contact_geom`` holds model geom ids.
    """
    return SimpleNamespace(nenv=sim._data.nenv, dtype=np.dtype(sim._data.dtype), **raw(sim, *names))


def local_force(sim):
    """Return ``(nenv, ncon_max, 6)`` force then torque per contact slot, in the axes of ``contact_frame``.

    The solved rows are decoded on the host by the ``contact_force`` reference; slots without
    active rows are zero.
    """
    data = batch(sim, 'contact_cand', 'efc_active', 'efc_force', 'contact_friction')
    return ops.reference('contact_force')(sim._model, data)


def efc_address(sim):
    """Return the first constraint row of each contact slot, ``-1`` without rows, as ``(nenv, ncon_max, 1)`` int32."""
    address = np.asarray(make_constraint_layout(sim._model).contact_efc_address, dtype=np.int32)
    return np.ascontiguousarray(np.broadcast_to(address[None, :, None], (sim._data.nenv, address.size, 1)))


def launch(name, sim, device, ports, **arguments):
    """Build the kernel of ``name`` for the simulation's model and launch it on ``device``.

    ``ports`` maps port names to ``(nenv, ...)`` arrays; only the ports the built kernel reads
    are passed. ``arguments`` go to the unit's ``build``. Returns ``{output port: (nenv, rows,
    width)}``. Units without a NumPy reference cannot run on a reference Sim: there the call raises
    ``ops.DeviceUnavailable``.
    """
    if device == 'reference':
        raise ops.DeviceUnavailable(f'{name}: the unit has no NumPy reference; '
                                    'call it on a Sim with device="simulator" or "trainium"')
    from neuron_sim.ops.adapters import port_names

    kernel = ops.build(name, sim._model, **arguments)
    reads, _ = port_names(kernel)
    return ops.launch(kernel, device=device, **{port: ports[port] for port in reads})
