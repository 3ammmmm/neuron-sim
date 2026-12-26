"""Slot alignment and single-owner frame output for FEM-rigid exchanges."""

from dataclasses import replace

import numpy as np

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.ops.operator import Operator
from neuron_sim.types import make_data_class

OPERATOR = Operator(
    name="fem_rigid_ports",
    summary="Slot alignment and single-owner frame output for FEM-rigid exchanges.",
    reference=(),
    kernel=(),
    static=(),
    host=("NODE_READS", "BODY_READS", "LINK_READS", "NODE_WRITES", "BODY_WRITES", "LINK_WRITES", "FrameOutputs",
          "bind", "Frame"),
    device_entry=None,
    status="chip",
    internal=False,
)

NODE_READS = fem.MOTION + ('fixed',)
BODY_READS = ('xpos', 'xquat', 'body_velocity', 'omega', 'body_fixed')
LINK_READS = ('active', 'stiffness', 'damping')
NODE_WRITES = ('node_force', 'node_reaction')
BODY_WRITES = ('body_force', 'body_torque', 'body_reaction', 'torque_reaction')
LINK_WRITES = tuple(name for name in exchange.BINDING.writes if name not in NODE_WRITES + BODY_WRITES)
FrameOutputs = make_data_class(exchange.BINDING.writes)


def _slots(source, target, count, name):
    source, target = np.asarray(source), np.asarray(target)
    for keys in (source, target):
        if (keys.shape != (count,) or keys.dtype.kind != 'i' or np.any(keys < 0)
                or np.unique(keys).size != count):
            raise ValueError(f'invalid {name} identities')
    order = np.argsort(target)
    if not np.array_equal(np.sort(source), target[order]):
        raise ValueError(f'mismatched {name} identities')
    return order[np.searchsorted(target[order], source)]


def bind(declaration, mesh, declared_body_id, body_id, *, link_id=None):
    """Return an exchange Model in live mesh, body and link order.

    declared_body_id labels the original body slots, not individual links.
    Reordering does not repeat the reference point containment search.
    """
    if mesh.reference.dtype != declaration.dtype:
        raise TypeError('mesh and exchange must share precision')
    if (mesh.nnode, mesh.ntet) != (declaration.nnode, declaration.ntet):
        raise ValueError('mesh counts changed')
    nodes = _slots(declaration.node_id, mesh.node_id, declaration.nnode, 'node')
    elements = _slots(declaration.element_id, mesh.element_id, declaration.ntet, 'element')
    bodies = _slots(declared_body_id, body_id, declaration.nbody, 'body')
    if link_id is None:
        link_id = declaration.link_id
    links = _slots(link_id, declaration.link_id, declaration.nlink, 'link')
    original = nodes[declaration.tets]
    if mesh.tets.shape != original.shape or mesh.tets.dtype.kind not in 'iu':
        raise ValueError('invalid tetrahedron layout')
    matches = mesh.tets[elements, :, None] == original[:, None, :]
    if not np.all(matches.sum(axis=2) == 1) or not np.all(matches.sum(axis=1) == 1):
        raise ValueError('tetrahedron membership changed')
    owner = declaration.owner[links].copy()
    bound = owner >= 0
    corners = matches.argmax(axis=2)[owner[bound]]
    weights = declaration.weights[links].copy()
    weights[bound] = np.take_along_axis(weights[bound], corners, axis=1)
    owner[bound] = elements[owner[bound]]
    arrays = dict(declaration.arrays, node_id=mesh.node_id, element_id=mesh.element_id, tets=mesh.tets,
                  link_id=declaration.link_id[links], owner=owner, weights=weights,
                  body_id=bodies[declaration.body_id[links]], local_anchor=declaration.local_anchor[links],
                  body_key=np.asarray(body_id))
    return replace(declaration, arrays=arrays)


class Frame:
    """One batch, one frame. Only commit publishes the ordered local outputs."""

    def __init__(self, model, nsubstep):
        if isinstance(nsubstep, bool) or not isinstance(nsubstep, (int, np.integer)) or nsubstep < 1:
            raise ValueError('expected a positive substep count')
        self.model = model
        self._count = nsubstep
        self._pending = None
        self._env_id = None
        self._staged = []
        self._committed = False

    def read(self, index, nodes, bodies, links):
        """Snapshot current FemData, COM state and link controls in bound slot order."""
        if self._pending is not None or index != len(self._staged) or index >= self._count or self._committed:
            raise ValueError('unexpected substep')
        if self._env_id is None:
            if (nodes.env_id.shape != (nodes.nenv,) or nodes.env_id.dtype.kind != 'i'
                    or np.any(nodes.env_id < 0) or np.unique(nodes.env_id).size != nodes.nenv):
                raise ValueError('invalid environment identities')
        elif not np.array_equal(nodes.env_id, self._env_id):
            raise ValueError('environment order changed')
        data = exchange.make_data(self.model, nodes.nenv)
        inputs = {}
        for source, names in ((nodes, NODE_READS), (bodies, BODY_READS), (links, LINK_READS)):
            for name in names:
                value = getattr(source, name).copy()
                value.flags.writeable = False
                inputs[name] = value
        data = data.replace(**inputs)
        exchange.validate(self.model, data)
        if self._env_id is None:
            self._env_id = nodes.env_id.copy()
        self._pending = data
        return data

    def stage(self, result):
        """Accept only a replace-style result of this pending read, once."""
        data = self._pending
        if data is None or any(getattr(result, name) is not getattr(data, name) for name in exchange.BINDING.reads):
            raise ValueError('missing or stale substep')
        outputs = {}
        for name in exchange.BINDING.writes:
            value, placeholder = getattr(result, name), getattr(data, name)
            if value is placeholder or value.shape != placeholder.shape or value.dtype != placeholder.dtype:
                raise ValueError(f'invalid substep output: {name}')
            outputs[name] = value.copy()
        self._staged.append(outputs)
        self._pending = None

    def commit(self):
        """Publish (environment, substep, slot, ...) once, without integrating forces."""
        if self._committed or len(self._staged) != self._count:
            raise ValueError('incomplete or already committed frame')
        outputs = {name: np.stack([step[name] for step in self._staged], axis=1)
                   for name in NODE_WRITES + BODY_WRITES + LINK_WRITES}
        result = FrameOutputs(len(self._env_id), self.model.dtype, **outputs)
        self._committed = True
        self._staged.clear()
        return result
