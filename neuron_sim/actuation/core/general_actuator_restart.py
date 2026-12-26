"""Lossless general_drive_step boundaries, independent of actuator and slot order."""

import json
from hashlib import sha256

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data, DynType, Model

OPERATOR = Operator(
    name="general_actuator_restart",
    summary="Lossless save and restore of general drive activation and controls by stable actuator IDs.",
    reference=(),
    kernel=(),
    static=("save_general_actuator", "restore_general_actuator"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


def _ids(values, name, count=None):
    ids = np.asarray(values)
    if (ids.ndim != 1 or (count is not None and ids.size != count) or (ids.size and ids.dtype.kind not in 'iu')
            or np.unique(ids).size != ids.size or np.any(ids < 0)
            or any(isinstance(value, (bool, np.bool_)) for value in values)):
        raise ValueError(f'invalid {name} IDs')
    return ids


def _layout(model, data, actuator_id):
    count = model.nactuator
    ids = _ids(actuator_id, 'actuator', count)
    order = np.argsort(ids)
    for field in (model.actuator_actadr, model.actuator_actnum, model.actuator_dyntype,
                  model.actuator_ctrladr, model.actuator_ctrlnum):
        if field.shape != (count,) or field.dtype.kind not in 'iu':
            raise ValueError('invalid actuator table')
    if model.nu != count or np.any(model.actuator_ctrlnum != 1):
        raise ValueError('expected one control per actuator')
    controls = _ids(model.actuator_ctrladr, 'control', count)
    if np.any(controls >= model.nu):
        raise ValueError('control address out of bounds')
    chamber_set = set(_ids(getattr(model, 'chamber_id', ()), 'chamber').tolist())
    if any(index >= count for index in chamber_set):
        raise ValueError('chamber index out of bounds')
    slots, channels = [], []
    for index in order:
        start = int(model.actuator_actadr[index])
        width = int(model.actuator_actnum[index])
        kind = DynType(int(model.actuator_dyntype[index]))
        if (kind == DynType.USER) != (index in chamber_set):
            raise ValueError('inconsistent chamber identity')
        expected = 2 if index in chamber_set else int(kind != DynType.NONE)
        valid = start == -1 if not width else 0 <= start <= model.na - width
        if width != expected or not valid:
            raise ValueError('invalid activation interval')
        slots.extend(range(start, start + width))
        channels.append((int(ids[index]), kind, width))
    if sorted(slots) != list(range(model.na)):
        raise ValueError('activation intervals must partition act')
    for field, size in ((data.act, model.na), (data.ctrl, model.nu)):
        if field.shape != (data.nenv, size) or field.dtype != data.dtype:
            raise ValueError('invalid drive state shape or dtype')
    header = json.dumps(['general-actuator-v1', data.dtype.str, data.nenv, channels]).encode() + b'\n'
    return header, np.asarray(slots, dtype=np.intp), controls[order]


def save_general_actuator(model: Model, data: Data, actuator_id, *, committed: bool) -> bytes:
    """Save completed act and a separate raw input snapshot, never rates or forces.

    actuator_id supplies one stable nonnegative integer per local actuator, including
    stateless ones. The caller owns physical model compatibility and the frame clock.
    """
    if committed is not True:
        raise ValueError('only committed activation may be saved')
    header, slots, controls = _layout(model, data, actuator_id)
    if not np.isfinite(data.act).all():
        raise ValueError('nonfinite activation')
    body = header + data.act[:, slots].tobytes() + data.ctrl[:, controls].tobytes()
    return body + sha256(body).digest()


def restore_general_actuator(model: Model, archive: bytes, target: Data, actuator_id, *,
                             env_ids=None, restore_ctrl: bool = False) -> Data:
    """Copy same-numbered rows into a new Data without advancing or running a segment.

    Keep next-frame commands unless explicitly replaying saved inputs. Derived fields
    remain target scratch, not valid outputs until the next drive evaluation.
    """
    header, slots, controls = _layout(model, target, actuator_id)
    size = len(header) + target.act.nbytes + target.ctrl.nbytes
    if (not isinstance(archive, bytes) or len(archive) != size + sha256().digest_size
            or not archive.startswith(header) or sha256(memoryview(archive)[:size]).digest() != archive[size:]):
        raise ValueError('incompatible or corrupt general actuator archive')
    if not isinstance(restore_ctrl, bool):
        raise ValueError('expected boolean restore_ctrl')
    rows = np.arange(target.nenv) if env_ids is None else _ids(env_ids, 'environment')
    if np.any(rows >= target.nenv):
        raise ValueError('environment index out of bounds')
    rows = rows.astype(np.intp, copy=False)
    act = target.act.copy()
    ctrl = target.ctrl.copy()
    saved = np.frombuffer(archive, act.dtype, act.size, len(header)).reshape(act.shape)
    if not np.isfinite(saved).all():
        raise ValueError('nonfinite activation')
    act[np.ix_(rows, slots)] = saved[rows]
    if restore_ctrl:
        inputs = np.frombuffer(archive, ctrl.dtype, ctrl.size, len(header) + act.nbytes).reshape(ctrl.shape)
        ctrl[np.ix_(rows, controls)] = inputs[rows]
    return target.replace(act=act, ctrl=ctrl)
