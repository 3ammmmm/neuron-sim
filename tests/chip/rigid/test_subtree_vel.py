from dataclasses import replace
from statistics import median
from unittest.mock import patch

import numpy as np
import pytest

from tests.support.chip_probe import MODELS, SIZES, Probe, empty_launch

pytestmark = pytest.mark.chip


def benchmark(segment, model_name, baseline=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from neuron_sim.rigid.core.velocity import kernel as velocity

    SEGMENTS = {'com_vel': com_vel, 'velocity': velocity, 'subtree_vel': subtree_vel}
    with patch.dict(_testing.STAGES, com_vel=('mj_fwdPosition',)):
        model, state = _testing.fixture(segment, model_name, 128, 0)
    kernel = SEGMENTS[segment].build(model)
    if kernel.input_names is not None:
        kernel = replace(kernel, reads=kernel.input_names, writes=kernel.output_names)
    probe = Probe(kernel)
    inputs = next(kernel.batches(state))
    stationary = [np.zeros_like(array) if name in ('qvel', 'cvel') else array
                  for name, array in zip(kernel.reads, inputs, strict=True)]
    for output in probe.run(*stationary):
        np.testing.assert_array_equal(output, 0.)
    runs = {}
    for size in SIZES:
        batches = size // 128
        arrays = [np.concatenate([array] * batches) for array in inputs]
        outputs = probe.run(*arrays)
        assert outputs
        for output in outputs:
            assert np.isfinite(output).all()
            for batch in np.split(output, batches):
                np.testing.assert_array_equal(batch.view('I'), output[:128].view('I'))
        if baseline is not None:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            runs[str(size)] = dict(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                                   fixed_us=baseline, fixed_fraction=baseline / launch,
                                   us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


def measure():
    from tests.support import segment_chip_measure as chip_measure
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from neuron_sim.rigid.core.velocity import kernel as velocity

    SEGMENTS = {'com_vel': com_vel, 'velocity': velocity, 'subtree_vel': subtree_vel}
    CASES = {name: MODELS + (('actuator',) if name == 'velocity' else ()) for name in SEGMENTS}
    baseline = empty_launch()
    kernels, measurements = {}, {}
    for segment, models in CASES.items():
        for model in models:
            kernels[f'{segment}/{model}'] = benchmark(segment, model, baseline)
        measurements[segment] = chip_measure.measure(segment, models, 128, 0)
    return dict(device='trn2', group=1, fixed_reference='time <- time, 1000 blocking launches, median',
                resources='per launch, post-allocation BIR, excluding reserved SBUF',
                kernels=kernels, measurements=measurements)


VELOCITY_SEGMENTS = ('com_vel', 'velocity', 'subtree_vel')
VELOCITY_CASES = [(segment, model) for segment in VELOCITY_SEGMENTS
                  for model in MODELS + (('actuator',) if segment == 'velocity' else ())]


@pytest.mark.parametrize('segment,model_name', VELOCITY_CASES)
def test_velocity_segment(segment, model_name):
    """Zero velocity gives zero outputs, and every 128-row batch of a larger launch gives the same bits."""
    benchmark(segment, model_name)


@pytest.mark.parametrize('segment', VELOCITY_SEGMENTS)
def test_velocity_measured(segment):
    """Every model case of the segment runs on the chip; the report compares it with the simulator and float32."""
    from tests.support import segment_chip_measure as chip_measure

    models = [model for name, model in VELOCITY_CASES if name == segment]
    result = chip_measure.measure(segment, models, 128, 0)
    assert result['chip'], result['cases']
    assert all(row['status'] in ('measured', 'not applicable') for row in result['cases']), result['cases']
