"""Force component of the netforce contact sensor against MuJoCo C readings, in the reference and in the kernel emitter.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.sensors.contact.contact_sensor_netforce.reference import netforce
from tests.support import compiled


@pytest.fixture
def corner():
    return mujoco.MjModel.from_xml_string('''
    <mujoco><option cone="elliptic"/><default><geom condim="6"/></default><worldbody>
      <geom name="floor" type="plane" size="2 2 .1"/>
      <geom name="slope" type="box" size="2 2 .1" pos="-.08 0 -.06" zaxis=".8 0 .6"/>
      <body pos="0 0 .19"><freejoint/><geom name="ball" size=".2"/></body>
    </worldbody><sensor>
      <contact data="force" reduce="netforce"/>
      <contact data="force" reduce="netforce" geom1="ball"/>
      <contact data="force" reduce="netforce" geom1="floor"/>
      <contact data="force" reduce="netforce" geom2="slope"/>
      <contact data="force" reduce="netforce" geom1="floor" geom2="slope"/>
    </sensor></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_contacts_and_singletons(corner, dtype):
    frames, forces, masks, flips, readings = [], [], [], [], []
    for env in range(3):
        state = mujoco.MjData(corner)
        mujoco.mj_forward(corner, state)
        assert state.ncon == 2
        frame = state.contact.frame.reshape(2, 3, 3).astype(dtype)
        assert not np.array_equal(frame[0, 0], frame[1, 0])
        state.contact.frame[:] = frame.reshape(2, 9)
        force = np.array([[2.17, -.31, .47, .11, .22, .33],
                          [1.23, .56, -.78, .44, .55, .66]], dtype=dtype) * (env + 1)
        for contact, wrench in zip(state.contact, force, strict=True):
            assert contact.dim == 6 and contact.efc_address >= 0
            state.efc_force[contact.efc_address:contact.efc_address + 6] = wrench
        mujoco.mj_sensorAcc(corner, state)
        reading = state.sensordata.reshape(5, 3).copy()
        assert all(np.any(single) and not np.array_equal(reading[0], single) for single in reading[2:4])

        floor = state.contact.geom[:, 0] == corner.geom('floor').id
        slope = state.contact.geom[:, 1] == corner.geom('slope').id
        assert floor.sum() == slope.sum() == 1 and not (floor & slope).any()
        both, neither = floor | slope, floor & slope
        mask = np.stack([both, both, floor, slope, neither])
        flip = np.stack([neither, floor, neither, neither, neither])
        order = np.roll(np.arange(2), env)
        frames.append(frame[order])
        forces.append(force[order])
        masks.append(mask[:, order])
        flips.append(flip[:, order])
        readings.append(reading)

    actual = netforce(np.stack(masks), np.stack(flips), np.stack(frames), np.stack(forces))
    assert_fields({'sensordata': actual}, {'sensordata': readings}, 'sensor_acc', dtype=dtype)


@pytest.mark.parametrize('nenv,nslot', [(7, 0), (0, 3), (7, 3)])
def test_empty_selection(nenv, nslot):
    mask = np.zeros((nenv, 2, nslot), dtype=bool)
    frame = np.full((nenv, nslot, 3, 3), np.nan)
    force = np.full((nenv, nslot, 6), np.nan)
    np.testing.assert_array_equal(netforce(mask, mask, frame, force), np.zeros((nenv, 2, 3)))


kernel_corner = corner


def caller(group, sensors, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact.contact_sensor_netforce import kernel as device

    cx = _conv.Context(group)
    inputs = [cx.temp(*shape) for shape in ((sensors, count), (sensors, count), (count, 9), (count, 6))]
    resident = cx.live
    result = device.emit(cx, *inputs)
    assert cx.live == resident + 4 * group * sensors * 3
    shapes, ops, target = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(selected, flip, frame, force):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((selected, flip, frame, force)):
            nisa.dma_copy(dst=slots[index], src=source)
        device.execute_ops(slots, ops)
        out = nl.ndarray(shapes[target], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[target])
        return out

    return kernel, cx.peak


def cases(model, nenv):
    count = 4
    selected = np.zeros((nenv, 5, count), dtype=bool)
    flip = np.ones_like(selected)
    frame = np.full((nenv, count, 9), np.nan, dtype=np.float32)
    force = np.full((nenv, count, 6), np.nan, dtype=np.float32)
    readings = []
    state = mujoco.MjData(model)
    for env in range(nenv):
        mujoco.mj_forward(model, state)
        assert state.ncon == 2
        slots = np.roll(np.arange(count), env)[:2]
        frame[env, slots] = state.contact.frame
        assert not np.array_equal(frame[env, slots[0]], frame[env, slots[1]])
        state.contact.frame[:] = frame[env, slots]
        force[env, slots] = np.array([[2.17, -.31, .47, .11, .22, .33],
                                      [1.23, .56, -.78, .44, .55, .66]]) * (1 + env / 128)
        for contact, wrench in zip(state.contact, force[env, slots], strict=True):
            assert contact.dim == 6 and contact.efc_address >= 0
            state.efc_force[contact.efc_address:contact.efc_address + 6] = wrench
        mujoco.mj_sensorAcc(model, state)
        reading = state.sensordata.reshape(5, 3).copy()
        assert all(np.any(single) and not np.array_equal(single, reading[0]) for single in reading[2:4])
        readings.append(reading)
        floor = state.contact.geom[:, 0] == model.geom('floor').id
        slope = state.contact.geom[:, 1] == model.geom('slope').id
        both, neither = floor | slope, floor & slope
        selected[env][:, slots] = (both, both, floor, slope, neither)
        flip[env][:, slots] = (neither, floor, neither, neither, neither)
    return (selected, flip, frame, force), np.stack(readings)


@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 2)])
@pytest.mark.parametrize('backend', [pytest.param('sim', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
def test_c_netforce(kernel_corner, nenv, group, backend, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    (selected, flip, frame, force), reading = cases(kernel_corner, nenv)
    numpy_ref = netforce(selected, flip, frame.reshape(nenv, -1, 3, 3), force)
    kernel, peak = caller(group, *selected.shape[1:])
    indices = np.arange(128 * group) % nenv
    args = [array[indices].astype(np.float32).reshape(128, group, *array.shape[1:])
            for array in (selected, flip, frame, force)]
    if backend == 'sim':
        with _testing.simulator_only():
            out = nki.simulate(kernel)(*args)
            for array in args:
                array.reshape(128 * group, -1)[nenv:] = 0
            changed = nki.simulate(kernel)(*args)
            np.testing.assert_array_equal(changed.reshape(128 * group, -1)[:nenv],
                                          out.reshape(128 * group, -1)[:nenv])
    else:
        compiler = compiled.fresh()
        neff, out = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    assert out.shape == (128, group, selected.shape[1], 3)
    actual = out.reshape(-1, selected.shape[1], 3)[:nenv]
    got = {'sensordata': actual}
    assert_fields(got, {'sensordata': reading}, 'sensor_acc', dtype=np.float32)
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref})
