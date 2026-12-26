"""Dual-chamber fluid drives of the general drive: the model edit and the wider activation batch.

``Options(chambers=Chambers(...))`` selects the general drive and turns the listed unit motors into
double-acting fluid drives (``general_drive_step.static.with_chambers``). Each such actuator gets two
activation slots, the A and B chamber pressures, after the model's own slots; the general drive step advances
them with ``dual_chamber_drive``, and the actuator's ``ctrl`` is the valve command.

``prepare`` edits the model before the step is declared (keyframe activations get zero pressure in the new
slots). The batch was made for the model before the edit, so ``finish`` widens ``act`` and ``act_dot`` to the
new activation count, with zero in the new slots and the values of the old slots kept. On device
``"trainium"`` the batch is resident: ``finish`` reads the two fields back, widens them on the host and
places them again, so the trainium step (which emits ``dual_chamber_drive`` inside the general drive
kernel) sees the new slots. ``Sim.reset`` builds its start state from the edited model, so a reset also
starts the chambers at zero pressure; ``sim.write(act=...)`` sets other pressures.
"""

import dataclasses
from dataclasses import replace

import numpy as np

from neuron_sim.actuation.core.general_drive_step.static import with_chambers

PAIRED = ('area', 'volume0', 'forcerange')
SCALARS = ('bulk_modulus', 'valve_coef', 'leak_coef')
PRESSURES = ('supply_pressure', 'return_pressure')


def check(chambers):
    """Refuse chamber arrays whose shapes do not match ``actuator_id``, before anything is attached."""
    from neuron_sim.errors import OptionsError

    ids = np.asarray(chambers.actuator_id)
    if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu':
        raise OptionsError('actuation Options.chambers: Chambers.actuator_id is a nonempty 1-D sequence of actuator '
                           'IDs')
    count = ids.size
    for name in PAIRED:
        if np.shape(getattr(chambers, name)) != (count, 2):
            raise OptionsError(f'actuation Options.chambers: Chambers.{name} has shape '
                               f'{np.shape(getattr(chambers, name))}; '
                               f'expected ({count}, 2), one A/B pair per actuator')
    for name in SCALARS:
        if np.shape(getattr(chambers, name)) != (count,):
            raise OptionsError(f'actuation Options.chambers: Chambers.{name} has shape '
                               f'{np.shape(getattr(chambers, name))}; '
                               f'expected ({count},), one value per actuator')
    for name in PRESSURES:
        shape = np.shape(getattr(chambers, name))
        if shape not in ((), (count,)):
            raise OptionsError(f'actuation Options.chambers: Chambers.{name} has shape {shape}; expected a scalar or '
                               f'({count},)')
    substeps = chambers.substeps
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise OptionsError('actuation Options.chambers: Chambers.substeps is a positive integer')
    _check_values(chambers)


def _values(chambers, name):
    """``Chambers.<name>`` as a float64 array, refused with the field's name when it is not numeric."""
    from neuron_sim.errors import OptionsError

    value = getattr(chambers, name)
    try:
        kind = np.asarray(value).dtype.kind
    except (TypeError, ValueError, OverflowError):
        kind = 'O'
    if kind not in 'biuf':
        raise OptionsError(f'actuation Options.chambers: Chambers.{name} must be numeric, got {value!r}')
    with np.errstate(over='ignore'):
        return np.asarray(value, dtype=np.float64)


def _check_values(chambers):
    """Refuse chamber values the drive cannot run with, naming the field, before anything is attached.

    The same bounds the dual-chamber drive checks at its first step, so a bad value no longer stops the
    whole batch inside the step loop with a message that names no field.
    """
    from neuron_sim.errors import OptionsError

    for name in (*PAIRED, *SCALARS, *PRESSURES):
        if not np.isfinite(_values(chambers, name)).all():
            raise OptionsError(f'actuation Options.chambers: Chambers.{name} must be finite, got '
                               f'{getattr(chambers, name)!r}')
    for name in ('area', 'bulk_modulus'):
        if np.any(_values(chambers, name) <= 0):
            raise OptionsError(f'actuation Options.chambers: Chambers.{name} must be finite and positive, got '
                               f'{getattr(chambers, name)!r}')
    for name in ('valve_coef', 'leak_coef'):
        if np.any(_values(chambers, name) < 0):
            raise OptionsError(f'actuation Options.chambers: Chambers.{name} must be finite and nonnegative, got '
                               f'{getattr(chambers, name)!r}')
    forcerange = _values(chambers, 'forcerange')
    if np.any(forcerange[:, 0] > forcerange[:, 1]):
        raise OptionsError('actuation Options.chambers: Chambers.forcerange rows must be finite with lower <= upper, '
                           'got '
                           f'{chambers.forcerange!r}')


def prepare(chambers):
    """``Model -> Model``: the edit that adds the chambers (``with_chambers``) and pads keyframe activations."""
    fields = {field.name: getattr(chambers, field.name) for field in dataclasses.fields(chambers)}
    actuator_id = np.asarray(fields.pop('actuator_id'))

    def edit(model):
        edited = with_chambers(model, actuator_id, **fields)
        key = model.arrays.get('key_act')
        if key is None or key.ndim != 2 or key.shape[1] != model.na:
            return edited
        padded = np.concatenate([key, np.zeros((key.shape[0], edited.na - model.na), key.dtype)], axis=1)
        return replace(edited, arrays={**edited.arrays, 'key_act': padded})

    return edit


def finish(sim):
    """Widen ``act`` and ``act_dot`` of the batch to the edited model's activation count (zeros appended).

    A host batch gets wider arrays; a resident trainium batch (``sim._adapter`` set) gets its two fields
    placed again at the new width (:func:`_widen_resident`).
    """
    data = sim._data
    count = int(sim._model.na)
    held = int(data.fields['act'][0][0]) if sim._adapter else data.act.shape[1]
    extra = count - held
    if extra < 0:
        raise ValueError(f'actuation: the batch holds {held} activations; the model has {count}')
    if not extra:
        return
    if sim._adapter:
        sim._data = _widen_resident(data, count)
        return

    def widened(values):
        return np.concatenate([values, np.zeros((values.shape[0], extra), values.dtype)], axis=1)

    sim._data = data.replace(act=widened(data.act), act_dot=widened(data.act_dot))


def _widen_resident(data, count):
    """A copy of the resident batch ``data`` with ``act`` and ``act_dot`` placed again at width ``count``.

    Each field is read back whole (``device.read_field``), zero-padded to ``count`` columns and uploaded in
    batches of ``data.batch_rows`` rows, the last batch padded with the first row as ``device.upload`` does.
    The other fields keep their tensors; ``data`` itself is not changed.
    """
    from neuron_sim.runtime import device as _device

    if getattr(data, 'shards', ()):
        raise NotImplementedError('actuation Options.chambers: chambers need the batch on one core; state split '
                                  'across cores '
                                  'holds physics fields only')
    placed = data.replace(fields=data.fields.copy(), tensors=data.tensors.copy(), initial=data.initial.copy(),
                          written=set(data.written))
    size = placed.batch_rows
    for name in ('act', 'act_dot'):
        old = _device.read_field(data, name)
        dtype = data.fields[name][1]
        values = np.zeros((data.nenv, count), dtype)
        values[:, :old.shape[1]] = old
        placed.fields[name] = ((count,), dtype)
        placed.initial.pop(name, None)
        placed.written.discard(name)
        batches = placed.tensors[name] = []
        for start in range(0, placed.nenv, size):
            batch = values[start:start + size]
            if len(batch) < size:
                batch = np.concatenate((batch, np.broadcast_to(values[0], (size - len(batch), count))))
            batches.append(_device._upload_local(placed, batch, name, None))
    return placed
