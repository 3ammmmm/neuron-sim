"""fem_rotating_frame as a load term: the load on the free nodes of a mesh in an accelerating, spinning frame."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.fem.wiring.test_fem_surface_load import check_load


def test_fem_rotating_frame_term():
    frame = {name: np.array(value, np.float32) for name, value in
             dict(origin=(0, 0, 0), acceleration=(0, 0, 1), omega=(0, 0, 2), alpha=(.5, 0, 0)).items()}

    def force(mesh, entry):
        loads = ops.reference('fem_rotating_frame')(
            mesh.reference, mesh.tets, entry['density'], entry['position'], entry['velocity'], frame['origin'],
            frame['acceleration'], frame['omega'], frame['alpha'], valid=entry['valid'], fixed=entry['fixed'])
        assert_array_equal(loads.free_load, np.where(entry['fixed'][..., None], 0, loads.total_load))
        return loads.free_load

    check_load('fem_rotating_frame', frame, {name: np.zeros(3, np.float32) for name in frame}, force)
