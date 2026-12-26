"""Static cable mounts and frame-local addressing for cable_rigid_exchange."""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.coupling.cable_rigid import cable_rigid_ports as ports
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_endpoint_binding",
    summary="Static cable mounts and frame-local addressing for the cable-to-rigid exchange.",
    reference=(),
    kernel=(),
    static=(),
    host=("ADDRESS", "INPUTS", "EndpointBinding", "EndpointCommit", "EndpointFrame", "bind_exchange"),
    device_entry=None,
    status="chip",
    internal=False,
)

ADDRESS = ('connection_id', 'target_cable', 'target_node', 'coordinate', 'body_id', 'anchor')
INPUTS = tuple(name for name in ports.INPUTS if name not in ADDRESS)


def _identity(value):
    return (isinstance(value, (int, np.integer)) and not isinstance(value, bool)
            and 0 <= value <= np.iinfo(np.int32).max)


@dataclass(frozen=True)
class EndpointBinding:
    """Select material-order end 0/1 OR an absolute coordinate, never a node.

    rigid_id is a stable body key, not the exchange slot. None marks a fixed
    world support already prescribed by the cable state (no rigid reaction).
    The anchor is a COM-relative body-frame offset, or a world point for None.
    """

    connection_id: int
    cable_id: int
    rigid_id: int | None
    anchor: tuple[float, float, float]
    end: int | None = None
    coordinate: float | None = None

    def __post_init__(self):
        if not _identity(self.connection_id) or not _identity(self.cable_id):
            raise ValueError('invalid connection or cable ID')
        if self.rigid_id is not None and not _identity(self.rigid_id):
            raise ValueError('invalid rigid ID')
        if (self.end is None) == (self.coordinate is None):
            raise ValueError('select exactly one end or coordinate')
        if self.end is not None and (not _identity(self.end) or self.end > 1):
            raise ValueError('invalid material end')
        if self.end is None and self.rigid_id is None:
            raise ValueError('a world support requires a physical end')
        for name, shape in (('anchor', (3,)), ('coordinate', ())):
            value = getattr(self, name)
            if name == 'coordinate' and value is None:
                continue
            array = np.asarray(value)
            if (array.shape != shape or array.dtype.kind not in 'iuf' or not np.isfinite(array).all()
                    or np.any(np.abs(array.astype(float)) > np.finfo(np.float32).max)):
                raise ValueError(f'invalid {name}')
            object.__setattr__(self, name, tuple(map(float, array)) if shape else float(array))


@dataclass(frozen=True)
class EndpointCommit:
    bindings: tuple[EndpointBinding, ...]
    exchange: ports.Commit


@dataclass(frozen=True)
class EndpointFrame:
    bindings: tuple[EndpointBinding, ...]
    exchange: ports.ExchangePorts

    def commit(self, result, *, loads='force'):
        return EndpointCommit(self.bindings, ports.commit(self.exchange, result, loads=loads))


def bind_exchange(model, current, bindings, rigid_ids, inputs, *, previous=None):
    """Pack the current cable_resident snapshot for cable_rigid_exchange; inputs use binding order.

    rigid_ids follows the shared body axis of xpos. Run the device segment on
    frame.exchange.data, then pass frame.commit(result) as previous next time.
    Keep the link capacity constant while carrying the device ledger.
    """
    bindings = tuple(bindings)
    if set(inputs) != set(INPUTS):
        raise ValueError('expected only non-address exchange inputs')
    rigid_ids = tuple(rigid_ids)
    if (len(rigid_ids) != inputs['xpos'].shape[1] or not all(map(_identity, rigid_ids))
            or len(set(rigid_ids)) != len(rigid_ids)):
        raise ValueError('invalid rigid identity table')
    bodies = {key: slot for slot, key in enumerate(rigid_ids)}
    identities = {item.connection_id: item for item in bindings}
    if len(identities) != len(bindings):
        raise ValueError('duplicate connection ID')
    ends = [(item.cable_id, item.end) for item in bindings if item.end is not None]
    if len(set(ends)) != len(ends):
        raise ValueError('duplicate physical end')

    ledger = None
    count = len(current['cable_id'])
    if previous is not None:
        for old in previous.bindings:
            if identities.get(old.connection_id, old) != old:
                raise ValueError('changed mount requires a fresh connection_id')
        ledger = replace(previous.exchange, sources=tuple({} for _ in range(count)))

    shape = (count, len(bindings))
    address = {name: np.full(shape, -1, np.int32)
               for name in ('connection_id', 'target_cable', 'target_node', 'body_id')}
    address['coordinate'] = np.zeros(shape, np.float32)
    address['anchor'] = np.zeros((*shape, 3), np.float32)
    for link, item in enumerate(bindings):
        address['target_cable'][:, link] = item.cable_id
        address['anchor'][:, link] = item.anchor
        if item.rigid_id is not None:
            if item.rigid_id not in bodies:
                raise ValueError('unknown rigid ID')
            address['body_id'][:, link] = bodies[item.rigid_id]
        if item.coordinate is not None:
            address['connection_id'][:, link] = item.connection_id
            address['coordinate'][:, link] = item.coordinate
            continue
        rows, slots = np.nonzero(current['cable_id'] == item.cable_id)
        index = rows, slots, item.end
        nodes = current['endpoint_id'][index]
        if item.rigid_id is None:
            if np.any((nodes >= 0) & (~current['endpoint_fixed'][index] | current['moving'][index])):
                raise ValueError('expected a fixed world end')
            continue
        address['target_node'][rows, link] = nodes
        address['connection_id'][rows[nodes >= 0], link] = item.connection_id
    exchange = ports.bind_exchange(model, current, {**inputs, **address}, previous=ledger)
    return EndpointFrame(bindings, exchange)
