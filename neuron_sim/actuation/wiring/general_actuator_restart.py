"""Binds the simulation's activation and controls to save and restore by stable actuator IDs."""

from neuron_sim.actuation.core.general_actuator_restart import restore_general_actuator, save_general_actuator


def run(sim, device, action, actuator_id, archive=None, env_ids=None, restore_ctrl=False):
    """Save (``action='save'``) or restore (``action='restore'``) the committed ``act`` and ``ctrl``.

    Save returns the archive bytes. ``actuator_id`` gives one stable nonnegative integer per actuator.
    Restore copies the saved rows of ``env_ids`` (default all) into ``act`` and, with
    ``restore_ctrl=True``, into ``ctrl`` for the following steps, and returns the restored ``act`` and
    ``ctrl``. Works on a host batch only.
    """
    if device == 'trn':
        raise ValueError("general_actuator_restart: device 'trainium' keeps the batch on the device; "
                         'save and restore work on a host batch (cpu or simulator)')
    if action == 'save':
        if archive is not None or env_ids is not None or restore_ctrl:
            raise ValueError("general_actuator_restart: action='save' takes no archive, env_ids or restore_ctrl")
        return save_general_actuator(sim._model, sim._data, actuator_id, committed=True)
    if action != 'restore':
        raise ValueError(f"general_actuator_restart: action is 'save' or 'restore', not {action!r}")
    if archive is None:
        raise ValueError("general_actuator_restart: action='restore' needs archive=<the bytes of action='save'>")
    restored = restore_general_actuator(sim._model, archive, sim._data, actuator_id, env_ids=env_ids,
                                        restore_ctrl=restore_ctrl)
    sim.write(act=restored.act, ctrl=restored.ctrl)
    return {'act': restored.act, 'ctrl': restored.ctrl}
