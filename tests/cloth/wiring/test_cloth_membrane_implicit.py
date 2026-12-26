"""cloth_membrane_implicit as the node update of the cloth step: Options(integrator='implicit')."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.cloth.wiring import case

PARAMETERS = dict(warp=2., weft=1.5, shear=.5, stretch_damping=.125, shear_damping=.0625)


def test_cloth_membrane_implicit_integrator():
    model, snapshot = case.panel()
    _, before, after = case.stepped(model, snapshot, uv=case.PANEL_UV, integrator='implicit',
                                    parameters={'cloth_membrane_implicit': PARAMETERS})
    _, _, plain = case.stepped(model, snapshot)
    assert not np.array_equal(after['position'], plain['position'])
    for row, count in enumerate(before['count']):
        live = (slice(row, row + 1), slice(None, count))
        mass, fixed = before['mass'][live], before['fixed'][live]
        position, velocity = before['position'][live], before['velocity'][live]
        load = ops.reference('cloth_node_step')(
            before['faces'][row], np.zeros_like(after['triangle_force'][row:row + 1]), before['hinges'][row],
            after['bending_force'][row:row + 1], after['external_force'][live], mass, position, velocity, fixed,
            position, np.full(count, case.DT, np.float32), np.zeros(count, np.float32))
        expected = ops.reference('cloth_membrane_implicit')(
            case.face_uv(case.PANEL_UV, model, before['face_id'][row]), position, velocity, before['faces'][row],
            mass, load.total_force, case.DT, **PARAMETERS, fixed=fixed)
        assert expected.node_force.any()
        assert_array_equal(after['triangle_force'][row], expected.face_force[0])
        assert_array_equal(after['position'][live], expected.position)
        assert_array_equal(after['velocity'][live], expected.velocity)
        assert_array_equal(after['reaction'][live], expected.reaction)
