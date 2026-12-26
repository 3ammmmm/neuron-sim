"""Compile one kernel, read its resource counts, bind its inputs and launch it on the device.
"""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

from neuron_sim.runtime import loader, plan
from tests.support import fixtures as testing

MODELS = ('pendula', 'humanoid')
ENGINES = {'DVE': 'Vector', 'PE': 'Tensor', 'Activation': 'Scalar', 'Pool': 'GpSimd', 'DMA': 'DMA'}
SIZES = (128, 1024)


def resources(folder):
    path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(path.read_text())['functions']
    counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
    assert not counts.keys() - ENGINES.keys(), counts
    intervals = []
    for allocation in function['allocations']:
        for location in allocation['memorylocations']:
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                start = location['addr']
                intervals.append((start, start + location['dims'][1]))
    used = end = 0
    for start, stop in sorted(intervals):
        used += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(instructions={name: counts[key] for key, name in ENGINES.items()},
                sbuf_bytes_per_partition=used, neff_bytes=(folder / 'kernel.neff').stat().st_size)


def inline(name, context, function, *inputs):
    from neuron_sim.runtime import conv as _conv

    reads = tuple(f'input_{index}' for index in range(len(inputs)))
    writes = tuple(f'output_{index}' for index in range(context.instructions['DMA'] - len(inputs)))
    return _conv.Kernel(name, reads, writes, context.G, context.instructions, context.slot_bytes, function,
                        tuple(array.shape for array in inputs))


class Probe:
    """One device executable, with independent HBM batches for non-segment bindings."""

    # A probe stands in for the model in the device calls (_launch asks it for the executable) and in the
    # Sim reader of resident_view, whose read() looks up model tables such as geom_source. A probe binds
    # every input itself and carries no model tables: its outputs are the kernel's raw fields.
    arrays = MappingProxyType({})

    def __init__(self, kernel):
        from nki.compiler import driver

        from neuron_sim.runtime import device as _device

        self.kernel = kernel
        compile_neff = driver._compile_bir_to_neff

        def observe(graph, options, inputs):
            args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
            self.stats = resources(Path(options.artifacts_dir))
            self.shapes = [tuple(spec.shape) for spec in compiled.output_specs]
            return compiled

        started = perf_counter()
        with patch.object(driver, '_compile_bir_to_neff', observe):
            self.executable = _device._compile(kernel)
        self.stats.update(compile_load_s=perf_counter() - started, build_sbuf_bytes_per_partition=kernel.sbuf_peak,
                          emitted=kernel.instructions)

    def cache(self, key, factory):
        assert key[1] == self.kernel.segment and key[-1] == self.kernel.G
        return self.executable

    def bind(self, *inputs):
        from neuron_sim.runtime import device as _device
        from tests.support import kernel_contract_checks as _testing

        runtime, _ = _device._runtime()
        kernel = self.kernel
        group = kernel.G
        size = len(inputs[0])
        assert size % 128 == 0
        # Arrays are partition rows (size, G, ...) when the kernel packs G > 1 environments per partition:
        # partition p holds environments p * G .. p * G + G - 1, staged as size * G rows under
        # envs_per_partition=G. read() restores the partition rows.
        state = _device.DeviceData(size * group, np.float32, {}, {}, {}, envs_per_partition=group)
        outputs = [np.zeros((size, *shape[1:]), 'f') for shape in self.shapes]
        for name, array, shape in zip((*kernel.reads, *kernel.writes), (*inputs, *outputs),
                                      (*kernel.shapes, *self.shapes), strict=True):
            assert array.shape == (size, *shape[1:]) and array.dtype == np.float32
            if group > 1:
                assert array.shape[1] == group, (name, array.shape)
                array = array.reshape(size * group, *array.shape[2:])
            state.fields[name] = (array.shape[1:], array.dtype)
            state.tensors[name] = [runtime.NrtpyTensor.from_numpy(np.ascontiguousarray(batch), name, core_id=0)
                                   for batch in np.split(array, size // 128)]
        self.view = _testing.resident_view(self, state)

    def launch(self):
        from neuron_sim.runtime import device as _device

        launches = []
        _device._launch(self, self.view._data, self.kernel, launches)
        assert launches and all(event['executed'] == 'chip' for event in launches)
        return [event['seconds'] * 1e6 for event in launches]

    def read(self):
        values = tuple(self.view.read(*self.kernel.writes).values())
        group = getattr(self.view._data, 'envs_per_partition', 1)
        if group == 1:
            return values
        # A packed state reads back one row per environment; give the partition rows (rows, G, ...).
        return tuple(value.reshape(-1, group, *value.shape[1:]) for value in values)

    def run(self, *inputs):
        self.bind(*inputs)
        self.launch()
        first = self.read()
        self.launch()
        for left, right in zip(first, self.read(), strict=True):
            np.testing.assert_array_equal(left.view('I'), right.view('I'))
        return first


def run_inline(emit, data, folder=None):
    from tests.primitives import test_prim_recip as reciprocal

    function, context = reciprocal.program(emit, data.shape)
    return Probe(inline(emit.__name__, context, function, data)).run(data)


def empty_launch():
    from neuron_sim.runtime import device as _device

    model = loader.put_model(testing.model('pendula'))
    state = _device.upload(model, loader.make_data(model, 128, np.float32))
    step = plan.Step('copy', 'time <- time', 'integrate', 'benchmark')
    _device.run_segment(model, state, step)
    return median(_device.run_segment(model, state, step)[1]['launches'][0]['seconds'] for _ in range(1000)) * 1e6
