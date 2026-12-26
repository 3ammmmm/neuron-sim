import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation
from neuron_sim.actuation.core import actuation_shard_layout
from neuron_sim.runtime.shard import environment_shards
from neuron_sim.sim import Sim

XML = """<mujoco><option timestep="0.125"/>
    <worldbody><body><joint name="x" type="slide"/><joint axis="0 1 0"/><geom size="0.5"/></body></worldbody>
    <actuator><motor joint="x"/><general joint="x" dyntype="integrator" actearly="true" actrange="-1 1"/>
    <motor joint="x" ctrlrange="-0.5 0.5"/><general joint="x" dyntype="integrator"/></actuator></mujoco>"""
GROUPS = [[4, 1], [0, 2, 3]]


def test_actuation_shard_layout_tool():
    sim = Sim(XML, 5, 'reference')
    sim.attach(actuation.Options(drive='general'))
    sim.write(ctrl=np.arange(20, dtype=np.float32).reshape(5, 4))
    sim.step()
    layout = sim.tool('actuation_shard_layout', groups=GROUPS)
    expected = actuation_shard_layout.build(sim._model, environment_shards.build(sim._model, sim._data, GROUPS))
    assert layout.drives == expected.drives
    assert layout.placement.shards == expected.placement.shards
    for env in range(5):
        assert layout.inputs(env) == expected.inputs(env)
        assert layout.outputs(env) == expected.outputs(env)
    values = sim.read('ctrl', 'act')
    for env in range(5):
        for move in layout.control_updates(env, range(len(layout.drives))):
            whole = values['ctrl'].reshape(-1)[move.address.global_span]
            assert_array_equal(whole, values['ctrl'][env, layout.drives[move.actuator].ctrl])
        for move in layout.outputs(env):
            if move.field == 'act':
                whole = values['act'].reshape(-1)[move.address.global_span]
                assert_array_equal(whole, values['act'][env, layout.drives[move.actuator].act])
