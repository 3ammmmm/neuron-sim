"""render_basis_exchange as a tool: instances and camera views of a stepped simulation in Y-up centimetres."""

import numpy as np

from neuron_sim import ops
from tests.render.wiring.test_external_camera_packet import FAR, NEAR, same, stepped
from tests.render.wiring.test_render_instances import TABLE

Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float32)


def test_render_basis_exchange_tool():
    sim = stepped()
    instances = sim.tool('render_instances', **TABLE)
    rng = np.random.default_rng(5)
    linear, angular = (rng.uniform(-1, 1, (3, 3, 3)).astype(np.float32) for _ in range(2))
    result = sim.tool('render_basis_exchange', instances=instances, linear_velocity=linear, angular_velocity=angular,
                      basis=Y_UP, length_scale=100., near=NEAR, far=FAR)
    packet = sim.tool('external_camera_packet', near=NEAR, far=FAR)
    expected = ops.reference('render_basis_exchange')(
        instances, packet.view, np.broadcast_to(np.arange(2, dtype=np.int64), (3, 2)), linear, angular, Y_UP, 100.,
        packet.valid)
    same(result, expected)
    assert (result.camera_id >= 0).all()
