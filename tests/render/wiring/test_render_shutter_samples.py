"""render_shutter_samples as a tool: body poses sampled over a shutter that spans the last step."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.render.wiring.test_render_pose import moving
from tests.render.wiring.test_render_pose_sample import check, committed


def test_render_shutter_samples_tool():
    sim = moving()
    sim.step()
    time = sim.read('time')['time'][:, None]
    first = sim.tool('render_shutter_samples', shutter_open=time, shutter_close=time, fractions=np.array([0., 1.]))
    assert not first['samples'].history_valid.any()
    sim.step()
    current = committed(sim)
    opened, closed = first['frame'].time[:, None], current.time[:, None]
    fractions = np.array([0., .25, 1.])
    result = sim.tool('render_shutter_samples', previous=first['frame'], shutter_open=opened, shutter_close=closed,
                      fractions=fractions)
    check(result['frame'], current)
    check(result['samples'], ops.reference('render_shutter_samples')(current, first['frame'], opened, closed,
                                                                     fractions))
    assert result['samples'].history_valid.all()


@pytest.mark.simulator
def test_render_shutter_samples_tool_on_the_simulator():
    sim = moving(device='sim')
    sim.step()
    time = sim.read('time')['time'][:, None]
    first = sim.tool('render_shutter_samples', shutter_open=time, shutter_close=time, fractions=np.array([0., 1.]))
    record = ops.reference('render_shutter_samples', 'ShutterSamples')
    assert type(first['samples']) is record
    assert not first['samples'].history_valid.any()
    sim.step()
    current = committed(sim)
    opened, closed = first['frame'].time[:, None], current.time[:, None]
    fractions = np.array([0., .25, 1.])
    result = sim.tool('render_shutter_samples', previous=first['frame'], shutter_open=opened, shutter_close=closed,
                      fractions=fractions)
    samples = result['samples']
    assert type(samples) is record
    assert samples.history_valid.all()
    expected = ops.reference('render_shutter_samples')(current, first['frame'], opened, closed, fractions)
    for name in record._fields:
        value, target = np.asarray(getattr(samples, name)), np.asarray(getattr(expected, name))
        assert value.shape == target.shape, name
        if np.issubdtype(target.dtype, np.floating):
            np.testing.assert_allclose(value, target, rtol=1e-5, atol=1e-5, err_msg=name)
        else:
            np.testing.assert_array_equal(value.astype(target.dtype), target, err_msg=name)
