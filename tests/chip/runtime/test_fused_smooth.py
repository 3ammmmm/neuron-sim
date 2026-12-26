from statistics import median

import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from tests.support import fixtures as testing
from tests.support.chip_probe import Probe

pytestmark = pytest.mark.chip

MODELS = ('tendon', 'pendula', 'humanoid')


def _run(sim, probes):
    from neuron_sim.runtime import device as _device

    events = []
    for probe in probes:
        _device._launch(probe, sim._data, probe.kernel, events)
    assert events and all(event['executed'] == 'chip' for event in events)
    return sum(event['seconds'] for event in events) * 1e6, len(events)


def _measure(sim, probes):
    _, count = _run(sim, probes)
    assert count == len(probes)
    samples = [_run(sim, probes)[0] for _ in range(101)]
    return dict(launches_per_step=count, median_step_us=median(samples))


def _packed(model, group, fields):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    # A kernel that packs G environments per partition launches on a batch of 128 * G environment rows
    # staged under envs_per_partition=G; each field keeps its per-environment shape.
    state = _device.DeviceData(128 * group, np.float32, {}, {}, {}, envs_per_partition=group)
    table = layout.table(model)
    for field in fields:
        shape = tuple(layout.field_shapes(table[field], model)[0])
        dtype = np.float32 if table[field].kind == 'real' else np.int32
        state.fields[field] = (shape, np.dtype(dtype))
        state.initial[field] = dtype(0)
        state.tensors[field] = [None] if all(shape) else []
    return _testing.resident_view(model, state)


def benchmark(name, size):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_smooth

    source = testing.model(name)
    model = loader.put_model(source)
    group = size // 128
    names = fused_smooth.segments(model)
    fused = Probe(fused_smooth.build(model, group))
    leaves = [Probe(fused_smooth.MODULES[segment].build(model, group)) for segment in names]
    fields = tuple(dict.fromkeys(field for leaf in leaves for field in (
        leaf.kernel.writes if leaf.kernel.output_names is None else leaf.kernel.output_names) if field != '_empty'))
    writable = ('qpos', 'qvel', 'ctrl', 'act', 'qfrc_applied', 'xfrc_applied', 'mocap_pos', 'mocap_quat')
    required = set(fields + writable + fused.kernel.reads)
    separate, together = (_packed(model, group, required) for _ in range(2))
    assert fused.kernel.output_names == fused.kernel.writes == fields
    assert size % 128 == 0 and group >= 1, size
    states = testing.states(source, size, 710)
    values = {field: np.asarray([getattr(state, field) for state in states], np.float32) for field in writable}
    assert all(value.shape[0] == 128 * group for value in values.values())
    for sim in (separate, together):
        sim.write(**values)
    individual = _measure(separate, leaves)
    combined = _measure(together, [fused])
    expected, actual = separate.read(*fields), together.read(*fields)
    for field in fields:
        assert actual[field].dtype == expected[field].dtype == together._data.fields[field][1], field
        assert np.isfinite(actual[field]).all(), field
        np.testing.assert_array_equal(actual[field].view('u4'), expected[field].view('u4'), err_msg=field)
    assert 0 < fused.kernel.live_peak <= _conv.CAPACITY
    assert 0 < fused.kernel.sbuf_allocated == fused.stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert fused.stats['instructions']['DMA'] <= fused.kernel.instructions['DMA']
    return dict(G=group, segments=list(names), fields=list(fields), separate=individual, fused=combined,
                bitwise_equal=True, **fused.stats)


@pytest.mark.parametrize('size', (128, 1024))
@pytest.mark.parametrize('name', MODELS)
def test_fused_matches_leaves(name, size):
    result = benchmark(name, size)
    assert result['bitwise_equal'] and result['G'] == size // 128
    assert result['fused']['launches_per_step'] == 1
    assert result['separate']['launches_per_step'] == len(result['segments'])
