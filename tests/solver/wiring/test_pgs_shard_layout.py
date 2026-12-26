"""pgs_shard_layout as a tool: shard copies of the attached PGS solve fields and histories."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.solver import Options as RenderOptions
from neuron_sim.sim import Sim
from neuron_sim.solver.pgs import pgs_shard_layout
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, HISTORY
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import BALL, FLOOR, scene
from tests.solver.wiring.test_noslip_restart import groove


CAMERA = '<camera pos="0 -3 1" xyaxes="1 0 0 0 0 1" resolution="4 3"/>'


def _sim(render=()):
    source, _ = scene((CAMERA if render else '') + FLOOR + BALL)
    sim = Sim(source, 2, 'reference', options=(Options(method='pgs'), *render))
    sim.reset(qpos=np.array([[.125], [.25]], np.float32), qvel=np.array([[-1], [-.5]], np.float32))
    sim.step(2)
    return sim


def test_pgs_shard_layout_gather_matches_the_copy_plan():
    sim = _sim()
    ids = (1, 0)
    batch = sim.tool('pgs_shard_layout', ids=ids)
    expected = pgs_shard_layout.build(sim._model).select(2, ids).gather(sim._data)
    assert_array_equal(batch.global_ids, expected.global_ids)
    for name in BINDING.reads:
        assert_array_equal(getattr(batch, name), getattr(expected, name), name)


def test_pgs_shard_layout_scatter_writes_the_histories():
    sim = _sim()
    ids = (1,)
    batch = sim.tool('pgs_shard_layout', ids=ids)
    changed = batch.replace(pgs_impulse=batch.pgs_impulse + 1)
    copy = pgs_shard_layout.build(sim._model).select(2, ids)
    expected = copy.scatter(changed, sim._data, history_only=True)
    written = sim.tool('pgs_shard_layout', ids=ids, batch=changed)
    state = sim.solver('solver').read(*HISTORY)
    for name in HISTORY:
        assert_array_equal(written[name], getattr(expected, name), name)
        assert_array_equal(state[name], getattr(expected, name), name)
    assert_array_equal(state['pgs_impulse'][1], batch.pgs_impulse[0] + 1)


def test_pgs_shard_layout_needs_pgs():
    source, _ = scene(FLOOR + BALL)
    sim = Sim(source, 1, 'reference', options=(Options(method='cg'),))
    with pytest.raises(ValueError, match="method='pgs'"):
        sim.tool('pgs_shard_layout', ids=(0,))


def test_pgs_shard_layout_copies_a_variant_and_writes_its_state():
    from tests.solver.wiring.test_pgs_anisotropic import stepped
    from tests.solver.wiring.test_pgs_clutch import POSITION, SPEED
    from tests.solver.pgs.test_pgs_solve import MIXED
    from neuron_sim.solver.solver import Motors

    motors = Motors(axes=[0, 1], target=[1.5, -.5], torque_limit=[2., 1.])
    sim = stepped(Options(method='pgs', motors=motors), MIXED, POSITION, SPEED)
    ids = (0,)
    layout = pgs_shard_layout.build(sim._model).select(sim._data.nenv, ids).layout
    extra = tuple(name for name in layout.history if name not in HISTORY)
    assert 'pgs_motor_target' in extra
    state = sim.solver('solver').read(*extra)
    batch = sim.tool('pgs_shard_layout', ids=ids)
    for name in extra:
        assert_array_equal(getattr(batch, name), state[name][list(ids)], name)
    changed = batch.replace(pgs_motor_target=batch.pgs_motor_target + 1)
    written = sim.tool('pgs_shard_layout', ids=ids, batch=changed)
    expected = state['pgs_motor_target'].copy()
    expected[list(ids)] += 1
    assert_array_equal(written['pgs_motor_target'], expected)
    assert_array_equal(sim.solver('solver').read('pgs_motor_target')['pgs_motor_target'], expected)


def test_pgs_shard_layout_with_the_texture_chain():
    """A declared texture chain needs raster_uv in every bound batch; gather and scatter work as without it."""
    uv = np.random.default_rng(7).uniform(0, 1, (2, 1, 3, 4, 2)).astype(np.float32)
    ids = (1, 0)
    results = []
    for render in ((), (RenderOptions(texture=uv),)):
        sim = _sim(render)
        batch = sim.tool('pgs_shard_layout', ids=ids)
        written = sim.tool('pgs_shard_layout', ids=ids, batch=batch.replace(pgs_impulse=batch.pgs_impulse + 1))
        results.append((batch, written))
    (plain, plain_written), (textured, textured_written) = results
    assert_array_equal(textured.global_ids, plain.global_ids)
    for name in BINDING.reads:
        assert_array_equal(getattr(textured, name), getattr(plain, name), name)
    for name in HISTORY:
        assert_array_equal(textured_written[name], plain_written[name], name)


def test_pgs_shard_layout_gather_on_decomposed_meshes():
    """The shard batch holds contact_geom in model (piece) geom ids, as the PGS solve reads it."""
    sim = groove(Options(method='pgs'), island=True)
    ids = (1, 0)
    batch = sim.tool('pgs_shard_layout', ids=ids)
    expected = pgs_shard_layout.build(sim._model).select(2, ids).gather(sim._data)
    for name in BINDING.reads:
        assert_array_equal(getattr(batch, name), getattr(expected, name), name)
