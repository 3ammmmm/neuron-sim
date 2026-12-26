import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_linear_implicit import all_valid, check_written, explicit, stepped


def test_fem_prescribed_motion_nodal():
    constrained = np.zeros((6, 3), bool)
    constrained[1] = True
    constrained[4, 2] = True
    option = ops.Use('fem_prescribed_motion', constrained=constrained, support_id=np.zeros(6, np.int32), nsupport=1)
    target = np.empty((7, 6, 3), np.float32)

    def prepare(data):
        all_valid(data)
        target[:] = data.position + np.float32(1 / 256)

    mesh, entry, after = stepped(prepare, write={'target_position': target}, nodal=option)
    assert np.array_equal(entry['constrained'], np.broadcast_to(constrained, entry['constrained'].shape))
    plain = explicit(mesh, entry)
    result = ops.reference('fem_prescribed_motion')(
        plain.mass_load.nodal_mass, entry['position'], entry['velocity'], plain.nodal.internal_force,
        plain.mass_load.nodal_load, entry['constrained'], target, np.zeros(6, np.int32), 1, entry['dt'][:, 0])
    fixed = entry['fixed'][..., None]
    expected = dict(position=np.where(fixed, entry['position'], result.position),
                    velocity=np.where(fixed, entry['velocity'], result.velocity),
                    reaction=np.where(fixed, plain.reaction, result.reaction),
                    internal_force=plain.nodal.internal_force, total_force=plain.nodal.total_force)
    assert np.array_equal(expected['position'][:, 1], target[:, 1])
    check_written(after, expected, entry)
