"""Binds the simulation's solved equality rows to the position and rotation error of each equality."""

from numbers import Integral

from neuron_sim import ops
from neuron_sim.constraint.wiring._rows import row_keys


def _equality_ids(model, eq_ids):
    """Model equality ids of ``eq_ids`` (names or ids, one value or a sequence), in the order given."""
    from neuron_sim.sim import element_id

    if isinstance(eq_ids, (str, Integral)):
        eq_ids = (eq_ids,)
    return [element_id(model, 'equality', item) for item in eq_ids]


def run(sim, efc_pos, efc_active, device, eq_ids=None):
    """Position and rotation error of the model's equality constraints in the last solved frame.

    The rows are those of the start of the last step (or of the last ``sim.forward()``), read with
    ``sim.read``; on device ``"trainium"`` that read copies them from the device. The owner of each row
    comes from the model's fixed row layout, so contact rows are never counted as equality rows. The reduction runs on the
    host for every device. ``eq_ids`` holds equality names or ids, or one of them alone; a name is a full
    model name or, in a scene, the short name after the entity prefix when exactly one equality ends with
    it. None (default) reports every equality in model order.

    Returns the dict of ``equality_violation``: ``position``, ``rotation`` (both of the Sim dtype) and
    ``rows`` (int32), each ``(nenv, k)`` with one column per chosen equality. Raises ``UnknownNameError``
    for a name the model does not have, ``OutOfRangeError`` for an id out of range and ``InvalidTypeError``
    for a value that is neither a name nor an id (``device`` is not used: the rows are already on the host).
    """
    ids = None if eq_ids is None else _equality_ids(sim._model, eq_ids)
    efc_type, efc_id = row_keys(sim._model, efc_pos.shape)
    return ops.reference('equality_violation')(efc_pos, efc_type, efc_id, efc_active, sim._model.eq_type,
                                               eq_ids=ids)
