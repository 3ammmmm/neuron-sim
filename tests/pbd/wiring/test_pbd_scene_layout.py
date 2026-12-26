"""pbd_scene_layout as a tool: the tables of the two-triangle, two-tetrahedron mesh of the unit tests."""

from dataclasses import fields

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.pbd.core.pbd_scene_layout import pbd_scene_layout
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_scene_layout import CELLS, FACES, KINDS, MASS, POINTS
from tests.pbd.wiring.test_pbd_curve_length import term_sim
from tests.runtime.test_step_extension_behaviour import XML


def test_pbd_scene_layout_tool():
    keywords = dict(position=np.array(POINTS, np.float64), inv_mass=MASS, triangles=FACES, tetrahedra=CELLS)
    actual = Sim(XML, nenv=1, dtype=np.float64).tool('pbd_scene_layout', **keywords)
    expected = pbd_scene_layout(**keywords)
    assert_array_equal(actual.position, expected.position)
    assert_array_equal(actual.inv_mass, expected.inv_mass)
    for kind in KINDS:
        table, target = getattr(actual, kind), getattr(expected, kind)
        assert len(target.rest)
        for field in fields(target):
            value, wanted = getattr(table, field.name), getattr(target, field.name)
            if isinstance(wanted, np.ndarray):
                assert_array_equal(value, wanted, err_msg=f'{kind}.{field.name}')
            else:
                assert value == wanted, f'{kind}.{field.name}'


def test_pbd_scene_layout_is_not_a_term():
    with pytest.raises(ValueError, match='sim.tool'):
        term_sim(('pbd_scene_layout',))
