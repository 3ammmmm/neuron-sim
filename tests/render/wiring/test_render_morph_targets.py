"""render_morph_targets through the render_deformed_mesh tool: per-environment blend shapes placed on the bodies."""

import numpy as np

from neuron_sim import ops
from tests.render.export.test_render_morph_targets import mesh
from tests.render.wiring.test_render_deformed_mesh import INSTANCES, expected
from tests.render.wiring.test_render_pose import moving

TRI = np.array([[0, 1, 2], [0, 2, 3], [1, 3, 2]], np.int32)


def test_render_morph_targets_in_deformed_mesh():
    sim = moving()
    position, normal, targetid, vertid, dpos, dnormal = mesh(np.float32)
    weight = np.random.default_rng(3).uniform(-1, 2, (3, 3)).astype(np.float32)
    morph = {'position': position, 'normal': normal, 'targetid': targetid, 'vertid': vertid, 'dpos': dpos,
             'weight': weight, 'dnormal': dnormal}
    blended = ops.reference('render_morph_targets')(position, normal, targetid, vertid, dpos, weight[:, None],
                                                    dnormal).position[:, 0]
    assert not np.array_equal(blended[0], blended[1])
    for _ in range(2):
        sim.step()
        result = sim.tool('render_deformed_mesh', morph=morph, tri=TRI, **INSTANCES)
        _, target = expected(sim, blended, TRI)
        for value, reference in zip(result, target, strict=True):
            np.testing.assert_array_equal(value, reference, strict=True)
