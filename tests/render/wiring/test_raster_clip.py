"""Camera clip planes switched on for the raster: raster_clip renders the frame of every step."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from numpy.testing import assert_array_equal as equal

from neuron_sim import ops
from neuron_sim.render.solver import Options
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.render.wiring.test_shadow_depth_pass import SCENE

# camera 'high' sees the blocker at about 2.8 and the ground behind it from about 3; 'side' keeps everything
CLIP = np.array([[3., 20.], [.1, 20.]])


def lit(nenv=2, **options):
    """A lit two-camera Sim whose blocker slides, with ``options``."""
    sim = Sim(SCENE, nenv=nenv)
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(lighting=True, **options))
    return sim


def posed(sim):
    """The state at the start of the next step with its poses, as the raster pass of the step sees it."""
    from neuron_sim.rigid.core.camlight import reference as camlight
    from neuron_sim.rigid.core.com_pos import reference as com_pos
    from neuron_sim.rigid.core.kinematics import reference as kinematics

    # The step runs each stage on the model in the data's precision. camlight places the cameras: before the
    # first step the state holds no camera poses yet.
    model = sim._model.cast(sim._data.dtype)
    return camlight.run(model, com_pos.run(model, kinematics.run(model, sim._data)))


def test_raster_clip_step():
    sim, plain = lit(clip=CLIP), lit()
    for _ in range(2):
        expected = ops.reference('raster_clip')(sim._model, posed(sim), CLIP)
        sim.step()
        plain.step()
        images = sim.read('raster_depth', 'raster_geomid', 'raster_normal')
        equal(images['raster_geomid'], expected.raster_geomid)
        close(images['raster_depth'], expected.raster_depth, rtol=1e-6, atol=1e-6)
        close(images['raster_normal'], expected.raster_normal, rtol=1e-6, atol=1e-6)
        assert np.any(images['raster_geomid'] != plain.read('raster_geomid')['raster_geomid'])
        hit = images['raster_geomid'] >= 0
        depth = images['raster_depth']
        assert np.all((depth[:, 0][hit[:, 0]] >= 3) & (depth[:, 0][hit[:, 0]] <= 20))


def test_raster_clip_options():
    with pytest.raises(ValueError, match='lighting or texture'):
        Options(shadows=True, clip=CLIP)
    with pytest.raises(ValueError, match='clip'):
        lit(clip=CLIP[::-1, ::-1])


def simulated(nenv=2, **options):
    """``lit`` on device sim."""
    sim = Sim(SCENE, nenv=nenv, device='sim')
    sim.write(qvel=np.linspace(.2, .6, nenv, dtype=np.float32)[:, None])
    sim.attach(Options(lighting=True, **options))
    return sim


def on_host(segment):
    """True when the last step ran ``segment`` once, on the host."""
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == segment]
    return [(record['execution'], record['kernel']) for record in records] == [('host', ops.label(segment, 'host'))]


def light_step_on_host(**options):
    """Step a ``simulated`` Sim twice: render_light_step runs on the host, as its reference on the step's surface."""
    sim = simulated(**options)
    for _ in range(2):
        sim.step()
        assert on_host('render_light_step')
        expected = ops.reference('render_light_step')(sim._model, sim._data).raster_rgb
        equal(sim.read('raster_rgb')['raster_rgb'], expected)


@pytest.mark.simulator
def test_raster_clip_on_the_simulator():
    sim = simulated(clip=CLIP)
    for _ in range(2):
        sim.step()
        assert on_host('raster')
        expected = ops.reference('raster_clip')(sim._model, sim._data, CLIP)
        images = sim.read('raster_depth', 'raster_geomid', 'raster_normal')
        equal(images['raster_geomid'], expected.raster_geomid)
        equal(images['raster_depth'], expected.raster_depth)
        equal(images['raster_normal'], expected.raster_normal)


def test_raster_clip_by_name():
    """By name the operator takes the explicit camera table; without it, the table Options(clip=...) stored."""
    sim = lit(clip=CLIP)
    data = posed(sim)
    expected = ops.reference('raster_clip')(sim._model, data, CLIP)
    for result in (ops.run('raster_clip', sim._model, data, CLIP), ops.run('raster_clip', sim._model, data)):
        equal(result.raster_geomid, expected.raster_geomid)
        equal(result.raster_depth, expected.raster_depth)
    assert ops.get('raster_clip').devices == ('reference',)


def test_raster_clip_by_name_needs_a_table():
    sim = lit()
    with pytest.raises(ValueError, match='intervals'):
        ops.run('raster_clip', sim._model, posed(sim))
