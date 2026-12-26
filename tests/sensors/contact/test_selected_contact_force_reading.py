"""Selected contact force records written by the kernel emitter, against the reference and MuJoCo C readings.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.contact.core.contact_force import contact_force
from tests.contact.core.test_contact_sensor_force_witness import contact_force_witness, selected_readings
from tests.support import fixtures as testing


def _probe(group, width, address):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import selected_contact_force_reading as _selected_contact_force_reading

    cx = _conv.Context(group)
    target = cx.temp(width, 1)
    cx.fields['sensordata'] = target
    inputs = [cx.temp(*shape) for shape in ((1, 3), (2, 3), (1, 1), (1, 1))]
    live = cx.live
    _selected_contact_force_reading.emit(cx, *inputs, address)
    assert cx.live == live and cx.instructions['DMA'] == 0
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(sensordata, force, axes, valid, reversed_order):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((sensordata, force, axes, valid, reversed_order)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[0])
        return output

    return kernel, cx


def _cases(nenv, address, width):
    samples = []
    for separated in (False, True):
        mjm, solved, model, data = contact_force_witness(np.float32, separated=separated)
        forces = contact_force(model, data)[:, 0, :3]
        reference = selected_readings(mjm, model, data)
        for lane, source in enumerate(solved):
            for sensor, start in enumerate(mjm.sensor_adr):
                valid = data.contact_cand[lane, 0] >= 0
                reverse = mjm.sensor_objid[sensor] != data.contact_geom[lane, 0, 0]
                force = forces[lane] if valid else np.full(3, 63.)
                axes = data.contact_frame[lane, 0, :2] if valid else np.full((2, 3), -71.)
                samples.append((force, axes, valid, reverse, reference[lane, start:start + 9],
                                source.sensordata[start:start + 9]))
    lanes = (np.arange(nenv) + 1) % len(samples)
    force, axes, valid, reverse, numpy_ref, mujoco_reference = (np.stack(column)[lanes]
                                                           for column in zip(*samples, strict=True))
    initial = (np.arange(nenv * width, dtype=np.float32) + 1000).reshape(nenv, width)
    want_reference, want_c = initial.copy(), initial.astype(np.float64)
    want_reference[:, address:address + 9] = numpy_ref
    want_c[:, address:address + 9] = mujoco_reference
    fields = initial[:, :, None], force[:, None], axes, valid[:, None, None], reverse[:, None, None]
    return fields, want_reference, want_c


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,address,width', [(1, 1, 11), (7, 4, 20), (129, 2, 14)])
def test_selected_record(nenv, address, width, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    fields, numpy_ref, mujoco_reference = _cases(nenv, address, width)
    group = (nenv + 127) // 128
    kernel, cx = _probe(group, width, address)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].astype(np.float32).reshape(128, group, *field.shape[1:]) for field in fields]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    assert output.shape == (128, group, width, 1)
    actual = output.reshape(-1, width)[:nenv]
    got = {'sensordata': actual}
    _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': numpy_ref})
    testing.assert_fields(got, {'sensordata': mujoco_reference}, 'sensor_acc', dtype=np.float32)
    guards = (np.arange(width) < address) | (np.arange(width) >= address + 9)
    np.testing.assert_array_equal(actual[:, guards], fields[0][:, guards, 0])
