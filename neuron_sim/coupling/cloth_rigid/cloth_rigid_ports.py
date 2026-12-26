"""Model-local ports for an advance segment using the cloth step state and the cloth-to-rigid exchange."""

import numpy as np

from neuron_sim.cloth.core import cloth_step_state as cloth
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.static import BINDING as EXCHANGE
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.step_extension import StepExtension
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cloth_rigid_ports",
    summary="Model-local ports that carry cloth state and cloth-to-rigid exchange fields through an advance segment.",
    reference=(),
    kernel=(),
    static=(),
    host=("READS", "WRITES", "extension", "pack", "inputs", "exchange"),
    device_entry=None,
    status="chip",
    internal=False,
)

_RIGID = ('xpos', 'xquat', 'body_velocity', 'omega')
_CLOTH = ('position', 'velocity', 'count', 'faces', 'face_id', 'seam_id', 'seam_active')
_INT = ('attachment_id', 'attachment_face', 'attachment_seam', 'body', 'active_id')
_VECTOR = ('weights', 'local_offset', 'point_position', 'point_velocity', 'target_position',
           'target_velocity', 'point_force')


def _port(name):
    return ('cloth_' if name in _CLOTH else 'exchange_') + name


READS = tuple(map(_port, EXCHANGE.reads))
WRITES = tuple(map(_port, EXCHANGE.writes))


def _exchange_specs(model, nbody, nattachment):
    for name in EXCHANGE.reads + EXCHANGE.writes:
        if name in _CLOTH:
            continue
        if name == 'face_active':
            shape = (model.nface,)
        elif name in (*_RIGID, 'body_force', 'body_torque'):
            shape = (nbody, 4 if name == 'xquat' else 3)
        elif name == 'node_force':
            shape = (model.nnode, 3)
        else:
            shape = (nattachment, 3) if name in _VECTOR else (nattachment,)
        kind = 'int' if name in _INT else 'bool' if name in ('active', 'face_active') else 'real'
        zero = -1 if name in ('active_id', 'attachment_seam') else int(name == 'face_active')
        yield FieldSpec(_port(name), shape, kind, 'advance', _port(name), zero=zero)


def extension(model, nbody, nattachment, *, segment):
    """Declare the exchange-only contract under the caller's implementation name."""
    state = []
    for spec in cloth.FIELDS:
        name = 'cloth_' + spec.name
        state.append(FieldSpec(name, field_shapes(spec, model)[0], spec.kind, 'advance', name, zero=spec.zero))
    state.extend(_exchange_specs(model, nbody, nattachment))
    return StepExtension(Binding(segment, READS, WRITES), 'advance', tuple(state))


def _rows(env_id, source):
    ids = np.asarray(source['env_id'])
    if ids.shape != env_id.shape or ids.dtype.kind not in 'iu':
        raise ValueError('invalid environment IDs')
    slots = {int(key): slot for slot, key in enumerate(ids)}
    if len(slots) != len(ids) or slots.keys() != set(map(int, env_id)):
        raise ValueError('duplicate or missing environment ID')
    return np.array([slots[int(key)] for key in env_id], dtype=int)


def pack(model, data, rigid, attachments, *, face_active=True):
    """Pack validated cloth Data and two env_id-keyed mappings for bind_batch.

    Rigid states are world COM snapshots in body slot order. Attachment fields
    follow EXCHANGE, with material face/seam IDs, not slots. face_active follows
    the current cloth face slots. Pass the post-seam-update snapshot each time.
    """
    if type(data) is not model.data_class or data.dtype != model.reference.dtype:
        raise ValueError('different cloth binding')
    bodies = _rows(data.env_id, rigid)
    links = _rows(data.env_id, attachments)
    xpos = np.asarray(rigid['xpos'])
    ids = np.asarray(attachments['attachment_id'])
    if xpos.ndim != 3 or ids.ndim != 2 or len(ids) != data.nenv:
        raise ValueError('invalid rigid or attachment axes')
    specs = {spec.name: spec for spec in _exchange_specs(model, xpos.shape[1], ids.shape[1])}
    initial = {'cloth_' + spec.name: getattr(data, spec.name).copy() for spec in cloth.FIELDS}
    for name in EXCHANGE.reads:
        if name in _CLOTH:
            continue
        spec = specs[_port(name)]
        shape = (data.nenv, *spec.shape)
        if name in _RIGID:
            value = np.asarray(rigid[name])
            if value.shape != shape or value.dtype != data.dtype:
                raise ValueError(f'invalid rigid state: {name}')
            initial[spec.name] = value[bodies]
            continue
        value = np.asarray(face_active if name == 'face_active' else attachments[name])
        if spec.kind == 'int':
            if value.dtype.kind not in 'iu' or np.any(value < -2**31) or np.any(value >= 2**31):
                raise ValueError(f'expected int32-compatible {name}')
            value = value.astype(np.int32, copy=False)
        elif spec.kind == 'bool':
            if value.dtype != np.bool_:
                raise TypeError(f'expected boolean {name}')
        else:
            value = value.astype(data.dtype, copy=False)
        value = np.broadcast_to(value, shape)
        initial[spec.name] = value.copy() if name == 'face_active' else value[links]
    return initial


def inputs(data):
    """Project only current exchange inputs, in the shared binding order."""
    return {name: getattr(data, port) for name, port in zip(EXCHANGE.reads, READS, strict=True)}


def exchange(data, run):
    """Use the caller-selected exchange entry; replace, never accumulate, its loads."""
    result = run(**inputs(data))
    updates = {}
    for name, port in zip(EXCHANGE.writes, WRITES, strict=True):
        value = getattr(result, name)
        if name == 'active_id':
            value = value.astype(np.int32)
        updates[port] = value
    return data.replace(**updates)
