"""range_scan on a Sim with decomposed meshes: the hit geoms are MJCF geom ids, as sim.read gives them.

The groove mesh (MJCF geom 0) splits into three convex pieces (model geoms 0 to 2), so the ball (MJCF geom 1)
is model geom 3. A height grid looks down on the nine unit cells of the groove; the ball rests on the far
corner cell.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms
from neuron_sim.sim import Sim, element_id

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import scene  # noqa: E402

MESH, BALL = 0, 1
CENTRES = [0.5, 1.5, 2.5]
# rows follow y, columns x: the two cells of the groove's channel are empty, the ball covers the far corner
EXPECTED = [[MESH, MESH, MESH], [MESH, -1, MESH], [MESH, -1, BALL]]


def groove():
    probe = '<body name="probe" pos="0 0 3"><site name="above"/></body>'
    source = scene('groove').replace('<worldbody>', f'<worldbody>{probe}')
    sim = Sim(source, 2, 'cpu', np.float32, options=(ns.contact.Options(nonconvex=True),))
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = (2.5, 2.5, 1.24)
    qpos[:, 3:7] = (1, 0, 0, 0)
    sim.write(qpos=qpos)
    sim.forward()
    return sim


def test_height_scan_names_mjcf_geoms():
    sim = groove()
    result = sim.query('range_scan', scan='height', site='above', x=CENTRES, y=CENTRES)
    assert result['geom'].dtype == np.int32
    for env in range(sim.nenv):
        assert_array_equal(result['geom'][env], EXPECTED)
    # the host entry names model geoms: later pieces and the ball are out of the MJCF range there
    site = element_id(sim._model, 'site', 'above')
    _, pieces = ops.locate('range_scan', 'host').height_scan(sim._model, sim._data, site, CENTRES, CENTRES)
    pieces = np.asarray(pieces)
    assert pieces.max() == 3
    assert_array_equal(result['geom'], source_geoms(sim._model, pieces.astype(np.int32)))

