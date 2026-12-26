"""shape_query as a query: sweep a model geom through the current scene of a simulation."""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.contact.convex_ccd.shape_query.host import batch
from neuron_sim.contact.convex_ccd.shape_query.static import prepare
from neuron_sim.sim import Sim

LOOSE, TOP = 4, 3          # the loose box is swept down onto the top box of the stack
START = np.array([-.02, .03, 1.], np.float32)
ROTATION = np.eye(3, dtype=np.float32)
DOWN = np.array([0, 0, -1], np.float32)
OUTPUTS = ('hit', 'fraction', 'geom', 'point', 'normal', 'overlaps', 'count')


def stack(device='reference', nenv=2):
    sim = Sim(str(neuron_sim.asset('boxstack/boxstack.xml')), nenv, device)
    sim.forward()
    return sim


def expected_sweep(sim):
    model = sim._model.cast(np.float32)
    poses = SimpleNamespace(**sim.read('geom_xpos', 'geom_xmat'))
    return ops.reference('shape_query')(prepare(model, LOOSE), batch(model, poses, START, ROTATION, DOWN))


def test_shape_query_sweeps_the_current_scene():
    sim = stack()
    before = sim.read('contact_cand', 'ncon')
    result = sim.query('shape_query', shape=LOOSE, start=START, rotation=ROTATION, displacement=DOWN)
    expected = expected_sweep(sim)
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name), err_msg=name, strict=True)
    np.testing.assert_array_equal(result.geom, TOP)
    assert ((result.fraction > 0) & (result.fraction < 1)).all()
    np.testing.assert_array_equal(result.count, 0)
    for name, value in sim.read('contact_cand', 'ncon').items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


def test_shape_query_candidates():
    sim = stack()
    result = sim.query('shape_query', shape=LOOSE, start=START, rotation=ROTATION, displacement=DOWN,
                       candidates=[0])
    np.testing.assert_array_equal(result.geom, 0)


@pytest.mark.simulator
def test_shape_query_on_the_simulator():
    sim = stack('sim')
    result = sim.query('shape_query', shape=LOOSE, start=START, rotation=ROTATION, displacement=DOWN)
    expected = expected_sweep(sim)
    bound = 16 * np.finfo(np.float32).eps
    for name in OUTPUTS:
        value, truth = getattr(result, name), getattr(expected, name)
        assert value.shape == truth.shape and value.dtype == truth.dtype, name
        if truth.dtype.kind == 'f':
            np.testing.assert_allclose(value, truth, rtol=bound, atol=bound, err_msg=name)
        else:
            np.testing.assert_array_equal(value, truth, err_msg=name)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_shape_query_with_one_diverged_environment(device):
    """One environment's geom poses are NaN: it reports a miss, the others get the same answer as before."""
    from neuron_sim.contact.wiring import shape_query as wiring

    sim = stack(device, nenv=3)
    poses = sim.read('geom_xpos', 'geom_xmat')
    clean = wiring.run(sim, sim._device, poses['geom_xpos'], poses['geom_xmat'], LOOSE, START, ROTATION, DOWN)
    xpos, xmat = poses['geom_xpos'].copy(), poses['geom_xmat'].copy()
    xpos[1, TOP, 0] = np.nan
    xmat[1, 0, 0] = np.inf
    result = wiring.run(sim, sim._device, xpos, xmat, LOOSE, START, ROTATION, DOWN)
    assert not result.hit[1] and result.fraction[1] == -1 and result.geom[1] == -1 and result.count[1] == 0
    np.testing.assert_array_equal(result.overlaps[1], -1)
    np.testing.assert_array_equal(result.point[1], 0)
    np.testing.assert_array_equal(result.normal[1], 0)
    for name in OUTPUTS:
        np.testing.assert_array_equal(getattr(result, name)[[0, 2]], getattr(clean, name)[[0, 2]], err_msg=name)
    np.testing.assert_array_equal(result.geom[[0, 2]], TOP)


def test_shape_query_names_a_nonfinite_input():
    sim = stack()
    for name, value in (('start', [np.nan, 0, 0]), ('rotation', np.full((3, 3), np.inf)),
                        ('displacement', [0, np.nan, 0])):
        args = dict(start=START, rotation=ROTATION, displacement=DOWN)
        args[name] = value
        with pytest.raises(ValueError, match=f'nonfinite query input: {name}'):
            sim.query('shape_query', shape=LOOSE, **args)
