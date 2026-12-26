"""Check the resident graph and execute its physical ports in NKI simulation."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from tests.rigid.integrators.test_rk4_stage_refresh_fixture import XML

MODELS = ('pendula', 'humanoid', 'boxstack')
SEGMENT = 'integrate_rk4'


def scene(name):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    source = mjref.with_options(testing.model(name), {'integrator': segments.INT_RK4,
                                                      **segments.SOLVER_POINTS['validation']})
    source = mjref.round_model_f32(source)
    return source, loader.put_model(source).cast(np.float32)


def frame(source, model, size, seed):
    rng = np.random.default_rng(seed)
    states = []
    for index in range(size):
        state = mujoco.MjData(source)
        state.time = np.float32(index / 256 + seed / 16)
        state.qvel[:] = rng.uniform(-.3, .3, model.nv).astype(np.float32)
        state.ctrl[:] = rng.uniform(-.1, .1, model.nu).astype(np.float32)
        state.act[:] = rng.uniform(-.1, .1, model.na).astype(np.float32)
        mujoco.mj_integratePos(source, state.qpos, state.qvel, .001)
        state.qpos[:] = state.qpos.astype(np.float32)
        mujoco.mj_forward(source, state)
        states.append(state)
    return loader.put_data(source, states, model, np.float32), states


def check_graph(program, model):
    from neuron_sim.rigid.integrators import rk4_plan as rk

    steps = {step.path: step for step in program.steps}
    assert len([step for step in program.steps if step.kernel.segment == 'acceleration']) == 3
    assert list(steps)[-2:] == ['finish', 'commit']
    initial = steps['initial'].outputs
    for field in rk.STATE:
        if field in initial:
            assert steps['finish'].inputs[field] == initial[field]
    for index in range(1, 4):
        prefix = f'stage{index}_'
        state = steps[prefix + 'state']
        assert steps[prefix + 'acceleration'].model is stage_model(model)
        for field in state.outputs:
            assert state.inputs[field] == initial[field]
        assert steps[prefix + 'kinematics'].inputs['qpos'] == state.outputs['qpos']
        assert steps[prefix + 'check_state'].inputs['qvel'] == state.outputs['qvel']
    for port, field in zip(rk.RATES, ('qvel', 'qacc', 'act_dot'), strict=True):
        if field not in initial:
            continue
        pack = steps['pack_' + port]
        expected = [initial[field]]
        for index in range(1, 4):
            prefix = f'stage{index}_'
            assert steps[prefix + 'state'].inputs[port] == expected[-1]
            if field == 'qvel':
                rotation = steps.get(prefix + 'rotation')
                expected.append(rotation.outputs[port] if rotation else steps[prefix + 'state'].outputs[field])
            elif field == 'qacc':
                expected.append(steps[prefix + 'check_state'].inputs[field])
            else:
                expected.append(steps[prefix + 'actuation'].outputs[field])
        assert [pack.inputs[f'rate_{row}'] for row in range(4)] == expected
        assert steps['finish'].inputs[port] == pack.outputs['rates']
    assert steps['commit'].inputs['previous_qacc'] == steps['finish'].inputs['previous_qacc']


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_model(name, monkeypatch):
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    _, model = scene(name)
    node = integrate_rk4.build_resident(model)
    assert node is integrate_rk4.build_resident(model)
    program = resident.build(model, node)
    check_graph(program, model)
    for index in range(1, 4):
        prefix = f'stage{index}_'
        paths = {step.path for step in program.steps}
        assert prefix + 'rotation' in paths
        if name != 'pendula':
            assert any(path.startswith(prefix + 'contact_assemble/') for path in paths)


def spring():
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    xml = XML.replace('<joint ', '<joint name="slide" ').replace('</mujoco>', '''
      <actuator><general joint="slide" dyntype="filter" dynprm=".2"/></actuator></mujoco>''')
    source = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(source).cast(np.float32)
    return source, model, resident.build(model, integrate_rk4.build_resident(model))


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['swap', 'overwrite', 'omit'])
def test_detect_corruption(fault):
    _, model, program = spring()
    check_graph(program, model)
    steps = []
    for step in program.steps:
        if fault == 'omit' and step.path == 'stage2_acceleration':
            continue
        if fault == 'swap' and step.path == 'pack_previous_qacc':
            swapped = {'rate_1': step.inputs['rate_2'], 'rate_2': step.inputs['rate_1']}
            step = replace(step, inputs=step.inputs | swapped)
        if fault == 'overwrite' and step.path == 'stage2_state':
            step = replace(step, inputs=step.inputs | {'qpos': 'stage1_state_qpos'})
        steps.append(step)
    with pytest.raises(AssertionError):
        check_graph(replace(program, steps=tuple(steps)), model)


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 128, 129])
def test_simulate(size):
    from neuron_sim.rigid.integrators import rk4_plan as rk

    source, model, program = spring()
    check_graph(program, model)
    host, states = frame(source, model, size, 3)
    for state in states:
        mujoco.mj_RungeKutta(source, state, 4)
    chunks = {name: [] for name in rk.STATE}
    for start in range(0, size, 128):
        ids = np.arange(start, start + 128) % size
        values = {key: getattr(host, key)[ids] for key in program.specs.keys() - program.slots.keys()}
        for step in program.steps:
            kernel = step.kernel
            args = [np.ascontiguousarray(values[step.inputs[key]], dtype).reshape(shape)
                    for key, shape, dtype in zip(rk._inputs(kernel), kernel.shapes, kernel.dtypes, strict=True)]
            result = kernel.simulate_batch(*args)
            outputs = result if isinstance(result, tuple) else (result,)
            for port, value in zip(rk._outputs(kernel), outputs, strict=True):
                values[step.outputs[port]] = value
        for name, parts in chunks.items():
            parts.append(values[program.commits[name]].reshape(128, *getattr(host, name).shape[1:]))
    actual = {name: np.concatenate(parts)[:size] for name, parts in chunks.items()}
    expected = {name: np.stack([getattr(state, name) for state in states]) for name in chunks}
    testing.assert_fields(actual, expected, SEGMENT, dtype=np.float32)
