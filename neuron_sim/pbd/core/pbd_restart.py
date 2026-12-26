"""Portable checkpoints at the committed PBD step boundary."""

import json
import zipfile
from dataclasses import asdict
from io import BytesIO

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.pbd.core import pbd_step_state as ports

OPERATOR = Operator(
    name="pbd_restart",
    summary="Save a committed PBD step as a portable checkpoint and bind the next step from it.",
    reference=(),
    kernel=(),
    static=("save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)


def _fields(plan):
    state = ports.STATE if plan.mode in ports.HISTORY_MODES else ('position', 'velocity')
    identity = tuple(name for name in ports.READ_ONLY if name not in ('acceleration', 'fixed', 'dynamic'))
    return state + identity


def save(state: ports.StepState) -> bytes:
    """Save one completed step, never solver scratch or an incoming warm start."""
    if not state.committed:
        raise ValueError('expected a committed PBD step')
    state.validate()
    metadata = json.dumps(asdict(state.plan), default=int)
    with BytesIO() as stream:
        np.savez(stream, plan=metadata, **{name: state.data[name] for name in _fields(state.plan)})
        return stream.getvalue()


def _load(snapshot):
    """The plan and the stored fields of the checkpoint bytes ``snapshot``; ValueError for anything else."""
    if not isinstance(snapshot, (bytes, bytearray, memoryview)):
        raise ValueError('pbd_restart: snapshot must be the bytes returned by save, not '
                         f'{type(snapshot).__name__}')
    try:
        # A single .npy array loads as an array, which is no context manager: TypeError or AttributeError.
        with np.load(BytesIO(snapshot), allow_pickle=False) as archive:
            plan = ports.Plan(**json.loads(archive['plan'].item()))
            files = sorted(archive.files)
            names = _fields(plan)
            if files != sorted(('plan', *names)):
                return plan, None, files
            return plan, {name: archive[name] for name in names}, files
    except (KeyError, TypeError, ValueError, AttributeError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f'pbd_restart: not a PBD checkpoint: {error}') from error


def _previous(snapshot):
    plan, data, files = _load(snapshot)
    if data is None:
        raise ValueError(f'incorrect PBD checkpoint fields: {files}')

    position = data['position']
    if position.ndim != 3:
        raise ValueError('invalid checkpoint position axes')
    for name, shape, dtype, zero in ports._layout(plan, len(position), position.dtype):
        if name not in data:
            data[name] = np.full(shape, zero, dtype)
        elif data[name].shape != shape or data[name].dtype != dtype:
            raise ValueError(f'invalid checkpoint field: {name}')
    data['fixed'][:] = data['valid'] & (data['inv_mass'] == 0)
    data['dynamic'][:] = data['valid'] & (data['inv_mass'] > 0)
    data['original_position'][:] = position
    data['predicted_position'][:] = position
    data['distance_multiplier'][:] = data['history_multiplier']
    return ports.StepState(plan, data, committed=True)


def restore(snapshot: bytes, plan: ports.Plan, timestep, position, velocity, acceleration, inv_mass,
            valid, families, *, reset=None) -> ports.StepState:
    """Bind the next step with fresh inputs and initial values for reset/new nodes.

    Environment order and precision must be stable. Only batch can migrate
    nodes. Binding validates the previous commit and matches eligible history;
    the solver still owns seed conversion and final claim decisions.
    """
    return ports.bind(plan, timestep, position, velocity, acceleration, inv_mass, valid, families,
                      previous=_previous(snapshot), reset=reset)
