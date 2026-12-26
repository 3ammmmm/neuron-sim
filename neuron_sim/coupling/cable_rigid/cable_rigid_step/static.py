"""Model-local cable transaction: current grid, migration source and exchange ledger."""

from dataclasses import replace

from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import static as exchange
from neuron_sim.coupling.exchange.coupling_history_reset.static import CableHistory
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

CONFIG = 'cable_rigid_step.options'
NODES = ('inv_mass', 'external_force', 'rest_position', 'bending_stiffness')
EDGES = ('stiffness', 'damping', 'speed', 'min_length', 'max_length')
LINKS = ('rest_length', 'stiffness', 'damping')
INPUT = grid.STATE + grid.READ_ONLY
OWNERS = CableHistory._fields[3:]
LEDGER = tuple('link_' + name for name in CableHistory._fields)
# ``xpos`` (body origins) keeps the mounts on their bodies when a centre-of-mass pass moves ``xipos``
# (host._record_anchor).
RIGID = ('xipos', 'xquat', 'cvel', 'subtree_com', 'cdof', 'xpos')
BINDING = Binding(
    'cable_rigid_step',
    RIGID + tuple(prefix + name for prefix in ('grid_', 'old_') for name in INPUT)
    + tuple('drive_' + name for name in NODES + EDGES) + tuple('link_' + name for name in LINKS)
    + ('link_order',) + LEDGER,
    tuple('grid_' + name for name in grid.AXES) + tuple('old_' + name for name in INPUT)
    + tuple('link_' + name for name in exchange.BINDING.writes + OWNERS)
    + ('claimed_slot', 'qfrc_coupling'),
)


def fields(model, links):
    dims = grid.dimensions(model)
    nodes = (dims.ncable, dims.capacity)
    bodies = (model.nbody, 3)
    for spec in grid.FIELDS:
        for prefix in (('grid_', 'old_') if spec.name in INPUT else ('grid_',)):
            yield replace(spec, name=prefix + spec.name, put=prefix + spec.name)

    def field(name, shape, kind='real', zero=0):
        return FieldSpec(name, shape, kind, 'coupling', name, zero=zero)

    for name in NODES:
        vector = name in ('external_force', 'rest_position')
        yield field('drive_' + name, (*nodes, 3) if vector else nodes)
    for name in EDGES:
        yield field('drive_' + name, (dims.ncable, dims.nsegment))
    for name in LINKS + ('fraction', 'material', 'tension', 'coordinate'):
        yield field('link_' + name, (links,))
    for name in ('point', 'point_velocity', 'anchor_position', 'anchor_velocity', 'point_force', 'history_impulse'):
        yield field('link_' + name, (links, 3))
    for name in ('body_force', 'body_torque', 'body_impulse', 'angular_impulse'):
        yield field('link_' + name, bodies)
    for name in ('node_force', 'node_impulse'):
        yield field('link_' + name, (*nodes, 3))
    for name in ('order', 'history_id', 'target_node', 'target_cable', 'rigid_id', 'left', 'right', 'cable_slot'):
        yield field('link_' + name, (links,), 'int', -1)
    yield field('link_active', (links,), 'bool')
    yield field('link_committed', (), 'int', -1)
    yield field('claimed_slot', (links,), 'int', -1)
    yield field('qfrc_coupling', (model.nv,))
