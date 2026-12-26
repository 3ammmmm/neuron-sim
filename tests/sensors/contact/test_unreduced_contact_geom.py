from pathlib import Path

import numpy as np
import pytest

from tests.support import compiled
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.contact.contact_unreduced_geometry import write_geometry


def _caller(group, count, capacity, channels, address, size):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.contact import unreduced_contact_geom as device

    cx = _conv.Context(group)
    backing = max(count, 1)
    matched = cx.temp(1, backing).cols(0, count)
    fields = {name: cx.temp(backing, width).rows(0, count)
              for name, width in (('dist', 1), ('pos', 3), ('frame', 9), ('flip', 1))}
    initial = cx.temp(size, 1)
    cx.fields['sensordata'] = initial
    before = cx.live
    source, valid = device.emit(cx, address, capacity, matched, **{name: fields[name] for name in channels})
    assert cx.live == before + 8 * capacity * group
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = (source.slot, valid.slot, initial.slot)

    @nki.jit
    def kernel(matched, dist, pos, frame, flip, initial):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((matched, dist, pos, frame, flip, initial)):
            nisa.dma_copy(dst=slots[index], src=field)
        device.execute_ops(slots, ops)
        outputs = []
        for index in targets:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel, cx


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,count,capacity,channels', [
    (129, 6, 3, ('dist', 'pos', 'frame', 'flip')), (7, 6, 2, ('dist',)),
    (7, 6, 4, ('pos',)), (1, 6, 3, ('frame',)), (7, 0, 2, ('dist', 'frame', 'flip')),
])
def test_unreduced_geometry(nenv, count, capacity, channels, backend, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    group = (nenv + 127) // 128
    lanes = np.arange(group * 128)
    patterns = ((0, 2, 4, 5), (1, 4), (), (1, 3, 5))
    matched = np.zeros((len(lanes), count), dtype=bool)
    origins = np.full((len(lanes), capacity), -1, dtype=np.int32)
    for env in lanes:
        records = [slot for slot in patterns[env % len(patterns)] if slot < count]
        matched[env, records] = True
        kept = records[:capacity]
        origins[env, :len(kept)] = kept
    tag = (lanes[:, None] * 7 + np.arange(count)).astype(np.float32)
    pos = np.stack((tag + 10, tag - 20, 2 * tag), axis=-1)
    frame = tag[..., None, None] + np.arange(9, dtype=np.float32).reshape(3, 3) - 17
    fields = dict(dist=(tag + 1) / 32, pos=pos, frame=frame, flip=(tag % 3 == 1))
    for field in (fields['dist'], pos, frame):
        field[~matched] = np.nan
    address = 2
    stride = sum({'dist': 1, 'pos': 3, 'frame': 3, 'flip': 0}[name] for name in channels)
    end = address + capacity * stride
    size = end + 3
    initial = (lanes[:, None] * size + np.arange(size) + 100).astype(np.float32)
    expected = write_geometry(initial, address, capacity, matched, **{name: fields[name] for name in channels})
    kernel, cx = _caller(group, count, capacity, channels, address, size)
    args = []
    for array, shape in zip((matched, *fields.values(), initial), cx.shapes[:6], strict=True):
        args.append(array.astype(np.float32).reshape(shape) if array.size else np.zeros(shape, np.float32))
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled.namespace()
        neff, outputs = compiler['compile_trn2'](kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    source, valid, actual = (out.reshape(len(lanes), -1)[:nenv] for out in outputs)
    assert source.dtype == valid.dtype == np.int32 and actual.dtype == np.float32
    np.testing.assert_array_equal(source, origins[:nenv])
    np.testing.assert_array_equal(valid, origins[:nenv] != -1)
    assert_fields({'sensordata': actual}, {'sensordata': expected[:nenv]}, 'sensor_pos', dtype=np.float32)
    np.testing.assert_array_equal(actual[:, :address], initial[:nenv, :address])
    np.testing.assert_array_equal(actual[:, end:], initial[:nenv, end:])
    np.testing.assert_array_equal(actual[:, address:end].reshape(nenv, capacity, stride)[valid == 0], 0)
