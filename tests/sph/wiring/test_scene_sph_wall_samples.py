"""``sim.tool('scene_sph_wall_samples', ...)`` against ``load_sph_wall_samples`` for the bodies of the model."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.scene_sph_wall_samples import load_sph_wall_samples
from tests.sph.wiring.test_sph_split_merge import attached


def test_tables_for_the_model_bodies():
    sim = attached()
    columns = dict(body_id=np.array([1, 0, 1]), boundary_id=np.array([5, 3, 4]),
                   boundary_local=np.arange(9.).reshape(3, 3), boundary_normal=np.ones((3, 3)),
                   boundary_area=np.array([.1, .2, .3]), material_id=np.array([0, 0, 1]),
                   boundary_valid=np.array([True, False, True]))
    tables = sim.tool('scene_sph_wall_samples', nmaterial=2, **columns)
    expected = load_sph_wall_samples(sim._model.nbody, 2, dtype=np.float64, **columns)
    for name in vars(expected):
        assert_array_equal(getattr(tables, name), getattr(expected, name))
    assert tables.boundary_local.dtype == np.float64
    assert len(tables.body_offset) == sim._model.nbody + 1
