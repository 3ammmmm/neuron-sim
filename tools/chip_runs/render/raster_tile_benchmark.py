"""Benchmark: single-core raster leaf timing.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.render.raster_tile_benchmark``.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

import numpy as np

from neuron_sim.runtime.layout_render import TILE_COLS, TILE_ROWS
from neuron_sim.runtime import device as _device
from neuron_sim.render.core import raster_planar_tile_depth as _raster_planar_tile_depth
from tests.support import kernel_contract_checks as _testing


def measure_window(submit, drain, read_tail, *, warmup, repeats, clock=perf_counter_ns):
    """Submit negative warmup indices then 0..repeats-1 on one ordered stream.

    Each ticket's result() must wait for device completion and return the
    number of logical outputs (excluding padding), not a submission ID.
    drain() fences prior stream work. read_tail() validates the final output.
    """
    if warmup < 0 or repeats <= 0:
        raise ValueError('expected warmup >= 0 and repeats > 0')
    for index in range(-warmup, 0):
        submit(index).result()
    drain()
    completed = valid = 0
    started = clock()
    tickets = [submit(index) for index in range(repeats)]
    submitted = clock()
    for ticket in tickets:
        count = ticket.result()
        if type(count) is not int or count < 0:
            raise RuntimeError('invalid completion count')
        valid += count
        completed += 1
    stopped = clock()
    return dict(warmup=warmup, requested=repeats, completed=completed, valid_outputs=valid,
                submit_ns=submitted - started, elapsed_ns=stopped - started, tail=read_tail())


class TileDepth:
    """Resident planar buckets; a shorter second plane wins the left half."""

    def __init__(self, slots):
        self.kernel = _raster_planar_tile_depth._build(1, slots)
        runtime, self.session = _device._runtime()
        self.model, sources, targets = _device._compile(self.kernel)
        self.inputs = []
        for marker in range(3):
            arrays = [np.zeros(shape, dtype) for shape, dtype in zip(self.kernel.shapes, self.kernel.dtypes,
                                                                    strict=True)]
            ids, coefficients, length, xy = arrays
            rows, cols = np.indices((TILE_ROWS, TILE_COLS))
            xy[:] = np.stack((cols.ravel(), rows.ravel()), axis=-1) + .5
            length.fill(slots)
            ids[:, :, :slots, 0] = 10 * marker + np.arange(slots)
            coefficients[:, :, :slots, 2:9:3] = -1
            coefficients[:, :, :slots, 11] = -0.25
            if slots == 2:
                coefficients[:, :, 1, 0] = -1
                coefficients[:, :, 1, 2] = -TILE_COLS / 2
                coefficients[:, :, 1, 11] = -0.5
            fields = dict(zip(self.kernel.reads, arrays, strict=True))
            self.inputs.append({key: runtime.NrtpyTensor.from_numpy(fields[name], key, core_id=0)
                                for key, name in sources.items()})
        self.reads = [{key: tensor.tensor_ref for key, tensor in batch.items()} for batch in self.inputs]
        self.outputs = {}
        self.writes = {}
        for key, name in targets.items():
            dtype = np.float32 if name == 'axial_depth' else np.int32
            size = self.model.output_tensors_info[key].size
            ref = self.session.allocate_tensor(size=size, core_id=0, name=key)
            self.outputs[name] = runtime.NrtpyTensor(ref, (128, TILE_ROWS, TILE_COLS), dtype, key)
            self.writes[key] = ref
        self.slots = slots

    def execute(self, marker, tiles):
        self.session.execute(self.model.model_ref, self.reads[marker], self.writes)
        return tiles * TILE_ROWS * TILE_COLS

    def check(self, marker, tiles):
        result = {name: tensor.numpy()[:tiles] for name, tensor in self.outputs.items()}
        near = (np.arange(TILE_COLS) < TILE_COLS // 2) & (self.slots == 2)
        expected = np.broadcast_to(near, (tiles, TILE_ROWS, TILE_COLS))
        np.testing.assert_array_equal(result['pixel_hit'], 1)
        np.testing.assert_array_equal(result['primitive_id'], 10 * marker + expected)
        depth = np.where(expected, 2., 4.).astype(np.float32)
        _testing.assert_kernel_fields('raster', '*', {'raster_depth': result['axial_depth']}, {'raster_depth': depth})
        return dict(marker=marker, hits=int(result['pixel_hit'].sum()))


def benchmark(warmup=2, repeats=16, windows=2):
    if windows <= 0:
        raise ValueError('expected positive windows')
    cases = []
    with ThreadPoolExecutor(max_workers=1) as stream:
        def drain():
            stream.submit(lambda: None).result()

        for slots, tiles in ((1, 7), (2, 128)):
            started = perf_counter_ns()
            leaf = TileDepth(slots)
            samples = []
            cases.append(dict(slots=slots, tiles=tiles, build_load_upload_ns=perf_counter_ns() - started,
                              sbuf_allocated=leaf.kernel.sbuf_allocated, instructions=dict(leaf.kernel.instructions),
                              windows=samples))
            for window in range(windows):
                marker = 1 + window % 2

                def submit(index, leaf=leaf, marker=marker, tiles=tiles):
                    return stream.submit(leaf.execute, marker if index == repeats - 1 else 0, tiles)

                def read_tail(leaf=leaf, marker=marker, tiles=tiles):
                    return leaf.check(marker, tiles)

                samples.append(measure_window(submit, drain, read_tail, warmup=warmup, repeats=repeats))
    return dict(leaf=leaf.kernel.segment, device='trn2', core=0, output_unit='logical tile pixel',
                completion='single FIFO host worker, blocking nrtpy.execute per ticket', cases=cases,
                rerun=(f'python -m tools.chip_runs.render.raster_tile_benchmark '
                       f'--warmup {warmup} --repeats {repeats} --windows {windows}'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=16)
    parser.add_argument('--windows', type=int, default=2)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
