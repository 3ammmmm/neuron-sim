"""Packs per-actuator thermal records into drive_thermal tables in the actuator order of a simulation.

``sim.tool('scene_drive_thermal', records={actuator name: DriveThermal, ...})`` returns the
``DriveThermalTable`` for the model's actuators, the simulation's environment count and its precision.
Actuators without a record are disabled slots.

A record key is the full actuator name or, in a Scene, the short name without the entity prefix when
exactly one actuator has it (``"elbow"`` for ``"arm/elbow"``), as ``sim.joint`` and ``sim.sensor`` take
names. An unknown key raises ValueError listing the actuator names; a short name that several entities
share raises ValueError listing the full names to choose from. An unnamed actuator cannot be given a
record; it appears in ``actuator_names`` as ``"actuator<i>"`` (its id; a suffix keeps it unique), a
disabled slot.
"""

import numpy as np

from neuron_sim.actuation.drives.scene_drive_thermal import load_drive_thermal


def _actuator_names(model):
    """The model's actuator names in id order, ``""`` for an unnamed actuator."""
    table = bytes(model.names)
    return tuple(table[int(start):table.index(b'\0', int(start))].decode() for start in model.name_actuatoradr)


def _placeholders(names):
    """``names`` with every empty name replaced by a unique ``actuator<i>`` placeholder."""
    taken = set(names)
    result = []
    for index, name in enumerate(names):
        if not name:
            name = f'actuator{index}'
            while name in taken:
                name += '_'
            taken.add(name)
        result.append(name)
    return tuple(result)


def _keyed(names, records):
    """``records`` keyed by full actuator names, short scene names resolved as ``neuron_sim.sim.name_index``."""
    from collections.abc import Mapping

    from neuron_sim.errors import UnknownNameError
    from neuron_sim.sim import name_index

    if not isinstance(records, Mapping):
        raise ValueError(f'scene_drive_thermal: records is a mapping of actuator name to DriveThermal, '
                         f'not {type(records).__name__}')
    keyed = {}
    for key, record in records.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f'scene_drive_thermal: records are keyed by actuator name, got {key!r}')
        try:
            full = names[name_index(names, 'actuator', key)]
        except UnknownNameError as error:
            raise ValueError(f'scene_drive_thermal: {error}') from None
        if full in keyed:
            raise ValueError(f'scene_drive_thermal: actuator {full!r} has more than one record')
        keyed[full] = record
    return keyed


def run(sim, records):
    names = _actuator_names(sim._model)
    keyed = _keyed(names, records)
    return load_drive_thermal(_placeholders(names), keyed, sim._data.nenv, dtype=np.dtype(sim._data.dtype))
