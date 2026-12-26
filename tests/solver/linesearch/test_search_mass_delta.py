import mujoco
import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from tests.support import fixtures as testing


@pytest.fixture
def mass():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide" axis="1 0 0"/><geom size=".1" mass="2"/>
      <body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    matrix = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, data, matrix)
    assert matrix[0, 1] != 0
    return matrix


def check_batch(mass, offset, search, alpha, dtype):
    expected = []
    for bias, direction, step in zip(offset, search, alpha, strict=True):
        linear = direction @ (mass @ bias)
        curvature = direction @ mass @ direction
        expected.append(step * linear + 0.5 * step**2 * curvature)
    matrices = np.broadcast_to(mass, (len(alpha), *mass.shape)).astype(dtype)
    delta = search_mass_delta(matrices, offset.astype(dtype), search.astype(dtype), alpha.astype(dtype))
    assert delta.shape == alpha.shape and delta.dtype == dtype
    testing.assert_fields({'solver_cost': delta}, {'solver_cost': np.array(expected)},
                          'solve_newton@training', dtype=dtype)
    return delta


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('steps', [(0., 0.), (0.5, 0.25), (6., 3.)], ids=['zero', 'descent', 'overshoot'])
def test_coupled_directions(mass, dtype, steps):
    offset = np.array([[2., 1.], [-1., 2.]])
    search = np.array([[-1., 0.], [1., -1.]])
    delta = check_batch(mass, offset, search, np.array(steps), dtype)
    if not any(steps):
        np.testing.assert_array_equal(delta, 0)
    elif steps[0] < 1:
        assert np.all(delta < 0)
    else:
        assert np.all(delta > 0)


def test_float32_equal_totals(mass):
    offset = np.array([[2.**20, 0.]])
    search = np.array([[-1., 1.]])
    alpha = np.array([2.**-6])
    start = offset[0]
    trial = start + alpha[0] * search[0]
    before, after = 0.5 * start @ mass @ start, 0.5 * trial @ mass @ trial
    assert after < before and np.float32(after) == np.float32(before)
    assert check_batch(mass, offset, search, alpha, np.float32)[0] < 0
