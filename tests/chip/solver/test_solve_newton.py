import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.newton.solve_newton import reference as numpy_ref
from tests.chip.solver.test_solve_newton_iter import _upload
from tests.support.chip_probe import ENGINES, SIZES, empty_launch
from tests.support.solver.newton_iter_inputs import pack
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

SEGMENT = numpy_ref.BINDING.segment
MODEL = 'humanoid'
OUTPUTS = numpy_ref.BINDING.writes


@chip_measure.harness_path()
def reference(size, variant):
    return chip_measure.runner.build_case(chip_measure.segments.get(SEGMENT), MODEL,
                                          chip_measure.mjref.model_files(MODEL)[0],
                                          variant=variant, nenv=size, seed=0)


def problem(size):
    case = reference(size, 'training')
    model = loader.put_model(case.mjm_e).cast(np.float32)
    return model, loader.put_data(case.mjm_e, case.inputs, model, np.float32)


def run(model, view):
    state = launcher.run_segment(model, view._data, SEGMENT, device='trn')
    assert state is view._data
    record = launcher.last_run()
    assert record['execution'] == 'chip'
    events = record['launches']
    assert len(events) == view._data.nenv // 128
    assert all(item['executed'] == 'chip' and item['nenv'] == 128 and item['seconds'] > 0 for item in events)
    return [item['seconds'] * 1e6 for item in events]


def same(first, second):
    for name in OUTPUTS:
        assert np.isfinite(first[name]).all(), name
        np.testing.assert_array_equal(first[name].view(np.uint32), second[name].view(np.uint32), err_msg=name)


@chip_measure.harness_path()
def test_validation():
    case = reference(128, 'validation')
    adapter = chip_measure.ResidentAdapter(str(chip_measure.ROOT))
    adapter.outputs = [name for name in layout.table(loader.put_model(case.mjm_e))
                       if name in (*OUTPUTS, 'ncon', 'nefc') or name.startswith(('efc_', 'contact_'))]
    actual, blocked = chip_measure.runner.execute(adapter, case, 'float32', 'trn')
    assert launcher.last_run()['execution'] == 'chip'
    assert np.all((actual['solver_niter'] >= 0) & (actual['solver_niter'] <= 100))
    checks = chip_measure.runner.compare(case, actual, chip_measure.metrics.Tolerances.load(),
                                         'float32', 'float32', blocked)
    assert checks and all(row.ok for row in checks), [row.line() for row in checks if not row.ok]


def resources(kernel, folder):
    path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    function, = json.loads(path.read_text())['functions']
    counts = Counter(item['engine'] for block in function['blocks'] for item in block['instructions'])
    instructions = {name: counts[key] for key, name in ENGINES.items()}
    instructions.update({key: counts[key] for key in counts.keys() - ENGINES.keys()})
    return dict(instructions=instructions,
                emitted=kernel.instructions, neff_bytes=(Path(folder) / 'kernel.neff').stat().st_size,
                build_sbuf_bytes_per_partition=kernel.sbuf_estimate, live_peak=kernel.live_peak,
                sbuf_bytes_per_partition=kernel.sbuf_allocated)


def benchmark(size, baseline):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    model, data = problem(size)
    view = _testing.resident_view(model, data)
    compile_neff = _device._compile_neff
    stats = {}

    def observe(kernel, folder):
        started = perf_counter()
        result = compile_neff(kernel, folder)
        stats.update(compile_s=perf_counter() - started, **resources(kernel, folder))
        return result

    with patch.object(_device, '_compile_neff', observe):
        run(model, view)
    first = view.read(*OUTPUTS)
    batches = size // 128
    steps = [run(model, view) for _ in range(1000 // batches)]
    same(first, view.read(*OUTPUTS))
    times = [duration for step in steps for duration in step]
    launch = median(times)
    mask = 1 << bit('SOLVER_NOT_SPD')
    assert not np.any(data.flags & mask)
    failed = int(np.count_nonzero(first['flags'] & mask))
    return dict(stats, launches=len(times), launches_per_step=batches, median_launch_us=launch,
                fixed_us=baseline, fixed_fraction=baseline / launch, us_per_env_step=median(map(sum, steps)) / size,
                not_spd=failed, not_spd_fraction=failed / size)


def probe(model, state, kernel):
    from neuron_sim.runtime import device as _device
    events = []
    _device._launch(model, state, kernel, events)
    assert len(events) == 1 and events[0]['executed'] == 'chip'
    return events[0]['seconds'] * 1e6


def parts(model, data, baseline):
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter
    entry = pack(data, numpy_ref.init(model, data))
    times = {}
    for name in ('round', 'hessian'):
        kernel = _solve_newton_iter.build(model, hessian_only=name == 'hessian')
        state = _upload(kernel, entry)
        if name == 'hessian':
            state.fields['H'] = ((model.nv, model.nv), np.dtype(np.float32))
            state.tensors['H'] = [None]
        inputs = {key: value[0] for key, value in state.tensors.items() if key in kernel.input_names}
        samples = []
        for _ in range(1001):
            samples.append(probe(model, state, kernel))
            for key, batch in state.spare:
                state.spare[key, batch] = state.tensors[key][batch]
                state.tensors[key][batch] = inputs[key]
        times[name] = median(samples[1:])
    return dict(round_us=times['round'], hessian_us=times['hessian'],
                net_fraction=(times['hessian'] - baseline) / (times['round'] - baseline))


def loops(model, data):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    model = replace(model, opt=replace(model.opt, iterations=2))
    results = []
    times = {}
    for mode in ('unrolled', 'fori_loop'):
        def emit(context, source, constants, *, device_loop, rolled=mode == 'fori_loop'):
            start, carry = solve_newton.emit(context, source, constants, device_loop=device_loop)
            opcode, count, body, options = context.ops[start]
            context.ops[start] = opcode, count, body, (rolled, options[1])
            return start, carry

        kernel = solve_newton._build(model, 1, None, emitter=emit)
        view = _testing.resident_view(model, data)
        probe(model, view._data, kernel)
        times[mode] = median(probe(model, view._data, kernel) for _ in range(1000))
        results.append(view.read(*OUTPUTS))
    same(*results)
    np.testing.assert_array_equal(results[0]['solver_niter'], 2)
    return dict(iterations=2, median_launch_us=times, bit_equal=True)


def measure():
    baseline = empty_launch()
    runs = {str(size): benchmark(size, baseline) for size in SIZES}
    model, data = problem(128)
    return dict(target='trn2', G=1, variant='training', seed=0, kernels={SEGMENT: {MODEL: runs}},
                loops=loops(model, data), parts=parts(model, data, baseline),
                measurements={SEGMENT: chip_measure.measure(SEGMENT, [MODEL], 128, 0)},
                methodology=dict(timing='1000 blocking execute calls after warmup; 128 rows per physical launch',
                                 fixed='median of 1000 time <- time calls',
                                 instructions='static post-coloring BIR by engine; not busy cycles',
                                 sbuf='slot_bytes estimate vs allocated non-reserved SB interval union per partition',
                                 parts='128 rows; separate Hessian and round medians minus fixed cost, including DMA',
                                 loops='128 rows; identical two-round budget, 1000 launches each'))
