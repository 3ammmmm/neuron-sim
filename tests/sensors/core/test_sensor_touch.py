"""C observations for fixed-slot TOUCH, including same-frame contact replay.

Then the NKI leaf and the lowered trn2 program against the same C frames.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.core.sensor_touch import reference as sensor_touch
from neuron_sim.sensors.core.sensor_touch import reference as numpy_ref
from tests.contact.core import test_touch_contact_ownership as ownership
from tests.support import compiled
from tests.support.fixtures import assert_fields

SHAPES = {'sphere': '.125', 'box': '.125 .0625 .0625', 'capsule': '.125 .125',
          'cylinder': '.125 .0625', 'ellipsoid': '.125 .0625 .125'}


def check(actual, expected):
    assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=actual.dtype)
    np.testing.assert_array_equal(actual[expected == 0], 0)


def pad(monkeypatch, dtype, cone, overlap, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    upstream = ownership._model(cone, overlap)
    states = [mujoco.MjData(upstream) for _ in range(nenv)]
    for env, state in enumerate(states):
        ownership._forward(upstream, state, dtype, env, 0)
    model = loader.put_model(upstream).cast(dtype)
    data = loader.put_data(upstream, states, model, dtype)
    ownership._match(upstream, model, data, states, metrics, mjref)
    expected = np.stack([state.sensordata for state in states])
    data.sensordata[:] = -37
    expected[:, 1] = -37
    return model, data, expected


def rays(kind, dtype, offset=0., dim=3):
    shape = f'type="{kind}" size="{SHAPES[kind]}"'
    upstream = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic"/>
      <worldbody><geom type="plane" size="1 1 .1" condim="{dim}"/>
        <site name="up" {shape} pos="{offset} 0 .25"/>
        <site name="wrong" {shape} pos="0 0 -.375"/>
        <body pos="0 0 .0625"><joint type="slide" axis="0 0 1"/>
          <geom size=".125" mass="1" condim="{dim}"/>
          <site name="down" {shape} pos="0 0 -.4375" quat="1 0 1 0"/></body>
        <body><geom size=".01" contype="0" conaffinity="0"/><site name="other" size="1"/></body>
      </worldbody><sensor><clock/><touch site="up"/><touch site="wrong"/>
        <touch site="down" cutoff="2"/><touch site="other"/><clock/></sensor></mujoco>''')
    state = mujoco.MjData(upstream)
    state.qpos[:] = state.qpos.astype(dtype)
    mujoco.mj_forward(upstream, state)
    assert state.ncon == 1 and state.sensordata[3] == 2
    model = loader.put_model(upstream).cast(dtype)
    data = loader.put_data(upstream, [state], model, dtype)
    data.sensordata[:] = -19
    expected = state.sensordata[None].copy()
    expected[:, [0, -1]] = -19
    return model, data, expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('overlap', [True, False])
def test_multiple_contacts(monkeypatch, dtype, cone, overlap):
    model, data, expected = pad(monkeypatch, dtype, cone, overlap, 7)
    result = sensor_touch.run(model, data).sensordata
    check(result, expected)
    np.testing.assert_array_equal(result[:, 1], -37)
    np.testing.assert_array_equal(data.sensordata, -37)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', SHAPES)
def test_oriented_ray(kind, dtype):
    model, data, expected = rays(kind, dtype)
    assert expected[0, 1] > 2 and expected[0, 2] == expected[0, 4] == 0
    check(sensor_touch.run(model, data).sensordata, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('offset', [.125, .1259765625])
def test_boundary(dtype, offset):
    model, data, expected = rays('box', dtype, offset)
    assert (expected[0, 1] > 0) == (offset == .125)
    check(sensor_touch.run(model, data).sensordata, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_same_body_has_no_rows(dtype):
    upstream = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><freejoint/>
      <geom size=".1"/><geom size=".1"/><site name="pad" size="1"/></body></worldbody>
      <sensor><touch site="pad"/></sensor></mujoco>''')
    state = mujoco.MjData(upstream)
    mujoco.mj_forward(upstream, state)
    assert state.ncon == 0
    model = loader.put_model(upstream).cast(dtype)
    data = loader.put_data(upstream, [state], model, dtype)
    data.sensordata[:] = 9
    check(sensor_touch.run(model, data).sensordata, state.sensordata[None])


@pytest.mark.parametrize('fault', ['force', 'region', 'address'])
def test_observation_detects_fault(monkeypatch, fault):
    model, data, expected = pad(monkeypatch, np.float32, 'pyramidal', False, 1)
    if fault == 'force':
        data.efc_force[:] = 0
    elif fault == 'region':
        data.site_xpos[..., 0] += 2
    else:
        monkeypatch.setattr(sensor_touch, 'run_family', _reversed_output(sensor_touch.run_family))
    with pytest.raises(AssertionError):
        check(sensor_touch.run(model, data).sensordata, expected)


def _reversed_output(run):
    def wrong_address(*args):
        result = run(*args)
        return result.replace(sensordata=result.sensordata[:, ::-1])
    return wrong_address


def compare(model, data, expected, actual):
    check(actual, expected)
    reference = numpy_ref.run(model, data).sensordata
    check(actual, reference)
    np.testing.assert_array_equal(actual[expected < 0], expected[expected < 0])


@pytest.mark.simulator
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 4), (129, 1)])
def test_nki_slots(monkeypatch, cone, nenv, group):
    from neuron_sim.sensors.core.sensor_touch import kernel

    model, data, expected = pad(monkeypatch, np.float32, cone, True, nenv)
    built = kernel.build(model, group)
    compare(model, data, expected, built.simulate(data).sensordata)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', SHAPES)
def test_nki_rays(kind):
    model, data, expected = rays(kind, np.float32)
    actual = launcher.run_segment(model, data, 'sensor_touch', device='sim')
    compare(model, data, expected, actual.sensordata)


@pytest.mark.simulator
@pytest.mark.parametrize('dim,offset', [(1, .125), (4, .1259765625), (6, 0.)])
def test_nki_boundary(dim, offset):
    from neuron_sim.sensors.core.sensor_touch import kernel

    model, data, expected = rays('box', np.float32, offset, dim)
    compare(model, data, expected, kernel.build(model).simulate(data).sensordata)


@pytest.mark.simulator
def test_nki_missing_force_detected(monkeypatch):
    from neuron_sim.sensors.core.sensor_touch import kernel

    model, data, expected = rays('sphere', np.float32)
    monkeypatch.setattr(kernel, 'normal_rows', lambda model: ())
    wrong = kernel.build(model).simulate(data).sensordata
    with pytest.raises(AssertionError):
        check(wrong, expected)


@pytest.mark.compiled
@pytest.mark.parametrize('cone,group', [('pyramidal', 1), ('elliptic', 4)])
def test_trn2(monkeypatch, tmp_path, cone, group):
    from neuron_sim.sensors.core.sensor_touch import kernel

    compiler = compiled.fresh()
    model, data, expected = pad(monkeypatch, np.float32, cone, True, 7)
    built = kernel.build(model, group)
    with built.compilation(tmp_path):
        neff, output = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                             simulate_compiled=True, artifacts_dir=str(tmp_path))
    assert Path(neff).stat().st_size > 0
    compare(model, data, expected, output.reshape(-1, model.nsensordata)[:data.nenv])
