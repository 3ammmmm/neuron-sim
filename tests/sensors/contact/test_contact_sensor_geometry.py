"""Geometry writeback of one selected contact per environment against frozen MuJoCo C readings.
"""

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from tests.scenarios import test_contact_sensor_geometry_host as frozen
from tests.constraint.core.test_efc_jac import compile_program


def wrapper(packet, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import contact_sensor_geometry as _contact_sensor_geometry

    cx = _conv.Context(group)
    reads = ('dist', 'pos', 'frame', 'initial')
    dist, pos, frame, initial = (cx.temp(packet[name][0].size, 1) for name in reads)
    cx.fields['sensordata'] = initial
    _contact_sensor_geometry.emit(cx, dist, pos, frame, *(packet[name] for name in (
        'sensor_intprm', 'sensor_adr', 'sensor_dim', 'direction')))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    output = initial.slot

    @nki.jit
    def kernel(dist, pos, frame, initial):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((dist, pos, frame, initial)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    cx.instructions['DMA'] += len(reads) + 1
    return _conv.Kernel('contact_sensor_geometry', reads, ('sensordata',), group, cx.instructions, cx.peak,
                        kernel, shapes[:len(reads)])


def compare(actual, reference):
    assert_fields({'sensordata': actual}, {'sensordata': reference}, 'sensor_pos', dtype=np.float32)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('field,nenv,swapped', [('dist', 7, False), ('pos', 129, False), ('normal', 129, False),
                                                ('normal', 1, False), ('normal', 7, True)])
def test_selected_geometry(field, nenv, swapped, compiled, tmp_path, monkeypatch):
    import nki

    from tests.support import kernel_contract_checks as _testing

    if swapped:
        xml = frozen.XML.replace('geom1="floor" geom2="ball"', 'geom2="floor" geom1="ball"').replace(
            '<contact name="normal" geom1="ball" geom2="floor"',
            '<jointvel joint="slide"/><contact name="normal" geom1="floor" geom2="ball"')
        monkeypatch.setattr(frozen, 'XML', xml)
    path, reference = frozen.save_case(tmp_path, field, np.float32)
    group = (nenv + 127) // 128
    lanes = (np.arange(128 * group) % 3 != 1).astype(np.intp)
    with np.load(path, allow_pickle=False) as archive:
        packet = dict(archive)
    if swapped:
        packet['direction'] = -packet['direction']
    replay = frozen.replay(packet)
    kernel = wrapper(packet, group)
    args = [packet[name][lanes].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True)]
    if compiled:
        result, _, counts = compile_program(kernel, args, tmp_path / 'trn2')
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel.function)(*args)
    actual = result.reshape(128 * group, -1)[:nenv]
    expected = reference[lanes[:nenv]]
    compare(actual, expected)
    compare(actual, replay[lanes[:nenv]])
    untouched = np.ones(expected.shape[1], dtype=bool)
    for address, width in zip(packet['sensor_adr'], packet['sensor_dim'], strict=True):
        untouched[address:address + width] = False
    np.testing.assert_array_equal(actual[:, untouched], packet['initial'][lanes[:nenv], :][:, untouched])
