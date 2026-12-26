"""Force-only net contact sensor writeback against MuJoCo C readings, in the reference and in the kernel.
"""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as numpy_ref
from tests.constraint.core.test_efc_jac import compile_program
from tests.support import fixtures as testing
from tests.support.fixtures import assert_fields

XML = '''<mujoco><option cone="{cone}"/><worldbody>
  <geom name="floor" type="plane" size="1 1 .125"/>
  <geom name="gap" type="plane" size="1 1 .125" pos="0 0 -4"/>
  <geom type="box" size="1 1 .0625" pos="0 0 {box_z}" condim="4"/>
  <body pos="0 0 .125"><freejoint/><geom name="ball" size=".15625"/></body>
</worldbody><sensor>
  <clock/>
  <contact name="forward" {forward} reduce="netforce" data="force" num="2" cutoff=".25"/>
  <contact geom1="ball" reduce="mindist" data="force"/>
  <contact name="reverse" {reverse} reduce="netforce" data="force"/>
  <contact geom1="ball" reduce="netforce" data="force torque"/>
</sensor></mujoco>'''


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('case', ['partial', 'add', 'absent', 'solved_pair'])
def test_reference_writeback(case, cone, dtype):
    target = 'gap' if case == 'absent' else 'ball'
    forward, reverse = f'geom1="{target}"', f'geom2="{target}"'
    if case == 'solved_pair':
        forward += ' geom2="floor"'
        reverse += ' geom1="floor"'
    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=cone, box_z=.3125 if case == 'partial' else -.0625,
                                                    forward=forward, reverse=reverse))
    model = put_model(mjm).cast(dtype)
    states = []
    for env in range(1 if case == 'solved_pair' else 3):
        state = mujoco.MjData(mjm)
        state.qvel[:2] = np.asarray([.31, -.19], dtype=dtype)
        mujoco.mj_forward(mjm, state)
        assert state.ncon == 2
        np.testing.assert_array_equal(state.contact.geom, [[0, 3], [3, 2]])
        state.contact.frame[:] = state.contact.frame.astype(dtype)
        state.contact.friction[:] = state.contact.friction.astype(dtype)
        if case != 'solved_pair':
            for contact, load in zip(state.contact, [2.17, 3.41 + env], strict=True):
                start = contact.efc_address
                assert start >= 0
                if cone == 'pyramidal':
                    width = 2 * (contact.dim - 1)
                    state.efc_force[start:start + width] = load / width
                else:
                    state.efc_force[start:start + contact.dim] = 0
                    state.efc_force[start] = load
        state.efc_force[:] = state.efc_force.astype(dtype)
        mujoco.mj_sensorAcc(mjm, state)
        normal = abs(state.sensor('forward').data[2])
        if case == 'partial':
            assert 0 < normal < 3.41 + env
        elif case == 'add':
            assert normal > 3.41 + env
        elif case == 'absent':
            assert normal == 0
        else:
            assert np.all(state.sensor('forward').data[:3] != 0)
        states.append(state)

    frame = put_data(mjm, states, model, dtype)
    np.testing.assert_array_equal(frame.contact_cand >= 0, [[True, False, True]] * len(states))
    frame.contact_geom[:, 1] = frame.contact_geom[:, 0]
    frame.contact_frame[:, 1] = np.nan
    sentinel = 101 + np.arange(frame.sensordata.size, dtype=dtype).reshape(frame.sensordata.shape)
    sentinel.flags.writeable = False
    actual = contact_netforce_writeback.run(model, frame.replace(sensordata=sentinel)).sensordata
    assert actual.dtype == dtype
    untouched = np.ones(mjm.nsensordata, dtype=bool)
    for name in ('forward', 'reverse'):
        sensor = mjm.sensor(name).id
        interval = slice(mjm.sensor_adr[sensor], mjm.sensor_adr[sensor] + mjm.sensor_dim[sensor])
        untouched[interval] = False
        expected = np.stack([state.sensordata[interval] for state in states])
        assert_fields({'sensordata': actual[:, interval]}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)
    np.testing.assert_array_equal(actual[:, untouched], sentinel[:, untouched])


def _frames(cone, nenv):
    xml = XML.format(cone=cone, box_z=-.0625, forward='geom1="ball"', reverse='geom2="ball"').replace(
        '</sensor>', '<contact name="pair" geom1="ball" geom2="floor" reduce="netforce" data="force"/>'
        '<contact name="absent" geom1="gap" reduce="netforce" data="force"/><clock/></sensor>')
    mjm = mujoco.MjModel.from_xml_string(xml.replace('name="floor"', 'name="floor" margin=".08" gap=".08"'))
    model = loader.put_model(mjm)
    base = mujoco.MjData(mjm)
    base.qvel[:2] = np.float32([.31, -.19])
    mujoco.mj_forward(mjm, base)
    np.testing.assert_array_equal(base.contact.geom, [[0, 3], [3, 2]])
    base.contact.frame[:] = base.contact.frame.astype(np.float32)
    base.contact.friction[:] = base.contact.friction.astype(np.float32)
    base.efc_force[:] = base.efc_force.astype(np.float32)
    solved = copy.copy(base)
    base.efc_force[:] = 0
    for contact in base.contact:
        base.efc_force[contact.efc_address] = 2.5
    cancel, changed, second_only, empty = (copy.copy(base) for _ in range(4))
    cancel.contact.frame[1] = cancel.contact.frame[0]
    changed.efc_force[changed.contact[1].efc_address] *= 2
    second_only.efc_force[second_only.contact[0].efc_address] = 0
    empty.qpos[2] += 2
    mujoco.mj_forward(mjm, empty)
    assert empty.ncon == 0
    inactive = copy.copy(base)
    inactive.qpos[2] = .25
    mujoco.mj_forward(mjm, inactive)
    np.testing.assert_array_equal(inactive.contact.efc_address, [-1])
    cases = [base, cancel, changed, second_only, empty, inactive, solved]
    for state in cases:
        mujoco.mj_sensorAcc(mjm, state)
    assert abs(base.sensor('forward').data[2]) == 5 > mjm.sensor('forward').cutoff.item()
    np.testing.assert_array_equal(cancel.sensor('forward').data, 0)
    assert np.all(solved.sensor('forward').data[:3] != 0)
    states = [cases[index % len(cases)] for index in range(nenv)]
    data = loader.put_data(mjm, states, model, np.float32)
    intervals = {}
    guards = np.ones(model.nsensordata, dtype=bool)
    for name in ('forward', 'reverse', 'pair', 'absent'):
        sensor = mjm.sensor(name).id
        start = model.sensor_adr[sensor]
        interval = slice(start, start + model.sensor_dim[sensor])
        intervals[name] = interval
        guards[interval] = False
    initial = 101 + np.arange(nenv * model.nsensordata, dtype=np.float32).reshape(nenv, -1)
    initial[:, ~guards] = np.nan
    np.testing.assert_array_equal(data.contact_cand[0] >= 0, [True, False, True])
    data.contact_geom[:, 1] = data.contact_geom[:, 0]
    data.contact_frame[:, 1] = np.nan
    data.efc_force[~data.efc_active] = np.nan
    return model, data.replace(sensordata=initial), intervals, guards, np.stack([state.sensordata for state in states])


def _relocate(model, data, kernel):
    starts = make_constraint_layout(model).contact_efc_address
    force = data.efc_force.copy()
    address = np.broadcast_to(starts, data.contact_cand.shape).copy()
    for lane, rows in enumerate(force):
        shift = int(starts[2]) if lane % 2 == 0 else 0
        rows[:] = np.roll(rows, -shift)
        address[lane] = np.where(data.efc_active[lane, starts], (starts - shift) % len(rows), -1)
    sources = {'efc_address': address, 'efc_force': force}
    lanes = np.arange(128 * kernel.G) % data.nenv
    return tuple(np.ascontiguousarray((sources[name] if name in sources else getattr(data, name))[lanes], dtype=dtype)
                 .reshape(shape) for name, dtype, shape in zip(kernel.input_names, kernel.dtypes, kernel.shapes,
                                                               strict=True))


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('nenv,runtime_addresses', [(1, False), (7, False), (129, True)])
def test_kernel_writeback(nenv, runtime_addresses, cone, backend, tmp_path):
    from neuron_sim.sensors.contact.contact_netforce_writeback import kernel as device
    from tests.support import kernel_contract_checks as _testing

    model, data, intervals, guards, expected = _frames(cone, nenv)
    reference = numpy_ref.run(model, data).sensordata
    kernel = device.build(model, (nenv + 127) // 128, runtime_addresses=runtime_addresses)
    if runtime_addresses:
        args = _relocate(model, data, kernel)
    else:
        args, = kernel.batches(data)
    if backend == 'nki':
        with _testing.simulator_only():
            output = kernel.simulate_batch(*args)
    else:
        output, seconds, opcodes = compile_program(kernel, args, tmp_path)
    actual = output.reshape(-1, model.nsensordata)[:nenv]
    np.testing.assert_array_equal(actual[:, guards].view(np.uint32), data.sensordata[:, guards].view(np.uint32))
    for interval in intervals.values():
        got = {'sensordata': actual[:, interval]}
        testing.assert_fields(got, {'sensordata': expected[:, interval]}, 'sensor_acc', dtype=np.float32)
        _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': reference[:, interval]})
    if nenv >= 5:
        forward = actual[:, intervals['forward']][:, :3]
        np.testing.assert_array_equal(forward[2] - forward[0], forward[3])
        assert np.any(forward[2] != 2 * forward[3])
        np.testing.assert_array_equal(forward, -actual[:, intervals['reverse']])


@pytest.mark.simulator
@pytest.mark.parametrize('disabled', ['sensor', 'contact'])
def test_disabled_fields(disabled):
    from neuron_sim.sensors.contact.contact_netforce_writeback import kernel as device
    from tests.support import kernel_contract_checks as _testing

    xml = XML.format(cone='elliptic', box_z=-.0625, forward='geom1="ball"', reverse='geom2="ball"')
    mjm = mujoco.MjModel.from_xml_string(xml.replace('cone="elliptic"/>', f'><flag {disabled}="disable"/></option>'))
    model = loader.put_model(mjm)
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    data = loader.put_data(mjm, [state], model, np.float32)
    initial = np.arange(model.nsensordata, dtype=np.float32)[None, :] + 1
    expected = initial.copy()
    if disabled == 'contact':
        for name in ('forward', 'reverse'):
            sensor = mjm.sensor(name).id
            start = model.sensor_adr[sensor]
            expected[:, start:start + model.sensor_dim[sensor]] = state.sensor(name).data
    with _testing.simulator_only():
        actual = device.build(model).simulate(data.replace(sensordata=initial)).sensordata
    np.testing.assert_array_equal(actual, expected)
