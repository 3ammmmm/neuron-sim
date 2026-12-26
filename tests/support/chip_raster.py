"""Compile and launch raster kernels on a NeuronCore and check the frames they produce."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


def engines(region):
    for block in region['blocks']:
        for instruction in block['instructions']:
            if 'blocks' in instruction:
                yield from engines(instruction)
            else:
                yield instruction['engine']


class Chip:
    def __init__(self, kernel):
        from nki.compiler import driver
        from neuron_sim.runtime import device as _device
        from tests.support import kernel_contract_checks as _testing

        assert kernel.sbuf_peak <= 212984
        self.stats = _testing.instruction_report(kernel)
        compile_neff = driver._compile_bir_to_neff

        def observe(graph, options, inputs):
            args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
            folder = Path(options.artifacts_dir)
            debug, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            graph_info = json.loads(debug.read_text())
            functions = graph_info.get('nki_functions', graph_info)['functions']
            self.stats['engines'] = Counter(engine for function in functions for engine in engines(function))
            self.stats['neff_bytes'] = Path(compiled.neff_path).stat().st_size
            self.shapes = [tuple(spec.shape) for spec in compiled.output_specs]
            return compiled

        kernel.input_names = tuple(f'arg{index}' for index in range(len(kernel.shapes)))
        with patch.object(driver, '_compile_bir_to_neff', observe):
            self.model, self.sources, self.targets = _device._compile(kernel)
        self.kernel = kernel
        self.stats['launch_us'] = []

    def __call__(self, *args):
        from neuron_sim.runtime import device as _device

        runtime, session = _device._runtime()
        arrays = dict(zip(self.kernel.input_names, args, strict=True))
        sources = {key: runtime.NrtpyTensor.from_numpy(arrays[name], key, core_id=0)
                   for key, name in self.sources.items()}
        outputs = {}
        for (key, name), shape in zip(self.targets.items(), self.shapes, strict=True):
            dtype = np.float32 if name in ('coefficients', 'raster_depth', 'raster_rgb', 'raster_normal') else np.int32
            size = self.model.output_tensors_info[key].size
            assert size == 4 * np.prod(shape)
            ref = session.allocate_tensor(size=size, core_id=0, name=key)
            outputs[key] = runtime.NrtpyTensor(ref, shape, dtype, key)
        reads = {key: tensor.tensor_ref for key, tensor in sources.items()}
        writes = {key: tensor.tensor_ref for key, tensor in outputs.items()}
        start = perf_counter()
        session.execute(self.model.model_ref, reads, writes)
        self.stats['launch_us'].append(round((perf_counter() - start) * 1e6, 2))
        return tuple(tensor.numpy().copy() for tensor in outputs.values())


def local_kernel(model, mismatch=False):
    """Bind the existing pixel consumer after localization, using x*a + y*b - (-base)."""
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster

    setup = _raster_setup.emit

    def connect(cx, model, fields, consume, *, consume_camera, max_segment):
        def local(context, segment):
            assert segment.count == 4
            adapted = []
            for source in segment.coefficients:
                packet = context.temp(2 * model.ngeom, 12)
                context.issue('copy', packet, source.rows(0, packet.shape[0]))
                for column in (2, 5, 8, 11):
                    context.issue('neg', packet.cols(column), packet.cols(column))
                adapted.append(packet)
            if mismatch:
                adapted[2], adapted[3] = adapted[3], adapted[2]
            consume_camera(context, replace(segment, coefficients=tuple(adapted)))
            for packet in adapted:
                context.release(packet)

        return setup(cx, model, fields, local, max_segment=max_segment)

    with patch.object(_raster_setup, 'emit', connect):
        return raster._build(model, 1, 8, 4)


def render(model, data, mismatch=False):
    kernel = local_kernel(model, mismatch)
    chip = Chip(kernel)
    rows, cols = np.indices((8, 16), dtype=np.float32).reshape(2, 128) + .5

    def launch(*args):
        xy = np.tile(np.stack((cols, rows)), (1, 1, len(kernel.tiles.indices), 1))
        return chip(*args[:6], xy, *args[7:])

    image = kernel.render(data, launch)
    np.testing.assert_array_equal(image.flags, data.flags)
    np.testing.assert_array_equal(image.overflow_count, data.overflow_count)
    assert len(chip.stats['launch_us']) == model.ncam
    return image, chip.stats


def check_frame(image, env, cam, covered, depths):
    from tests.support import kernel_contract_checks as _testing

    valid = covered.any(axis=-1)
    nearest = np.where(covered, depths, np.inf)
    expected = np.where(valid, nearest.argmin(axis=-1), -1)
    target = np.where(valid, nearest.min(axis=-1), -1).astype(np.float32)
    ids = image.raster_geomid[env, cam]
    depth = image.raster_depth[env, cam]
    assert ids.dtype == np.int32 and depth.dtype == np.float32
    np.testing.assert_array_equal(ids, expected, err_msg='occlusion identity')
    np.testing.assert_array_equal(depth > 0, valid)
    np.testing.assert_array_equal(depth[~valid], -1)
    _testing.assert_kernel_fields('raster', '*', {'raster_depth': depth}, {'raster_depth': target})
    error = abs(depth.astype(float) - target)
    return float(error.max()), float((error / (1 + abs(target.astype(float)))).max())
