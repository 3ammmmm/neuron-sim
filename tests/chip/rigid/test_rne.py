from statistics import median
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from tests.support.chip_probe import Probe, empty_launch

pytestmark = pytest.mark.chip

CASES = {'rne': ('pendula', 'humanoid'), 'tendon_bias': ('tendon/armature.xml',)}
SIZES = (128, 1024)


def fixture(segment, name, size):
    from tests.support import kernel_contract_checks as _testing
    with patch.dict(_testing.STAGES, rne=('mj_fwdPosition', 'mj_comVel')):
        return _testing.fixture(segment, name, size, 107)


@pytest.mark.parametrize('segment,name', [(segment, name) for segment in CASES for name in CASES[segment]])
@pytest.mark.parametrize('size', SIZES)
def test_resident(segment, name, size):
    from tests.support import kernel_contract_checks as _testing
    model, data = fixture(segment, name, size)
    results = []
    for _ in range(2):
        view = _testing.resident_view(model, data)
        state = launcher.run_segment(model, view._data, segment, device='trn')
        assert state is view._data
        events = launcher.last_run()['launches']
        assert len(events) == size // 128 and all(event['executed'] == 'chip' for event in events)
        actual = view.read('qfrc_bias')['qfrc_bias']
        assert actual.shape == data.qfrc_bias.shape and np.isfinite(actual).all()
        assert np.any(actual != data.qfrc_bias)
        results.append(actual)
    np.testing.assert_array_equal(results[0].view(np.uint32), results[1].view(np.uint32))


def benchmark(module, name, baseline):
    from tests.support import kernel_contract_checks as _testing
    runs = {}
    for size in SIZES:
        model, data = fixture(module.BINDING.segment, name, size)
        if not runs:
            probe = Probe(module.build(model))
        probe.view = _testing.resident_view(model, data)
        probe.launch()
        batches = size // 128
        steps = [probe.launch() for _ in range(1000 // batches)]
        times = [duration for step in steps for duration in step]
        launch = median(times)
        runs[str(size)] = dict(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                               fixed_us=baseline, fixed_fraction=baseline / launch,
                               us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


def measure():
    from neuron_sim.rigid.core.rne import kernel as rne
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias
    from tests.support import segment_chip_measure as chip_measure

    baseline = empty_launch()
    kernels = {}
    for module in (rne, tendon_bias):
        segment = module.BINDING.segment
        kernels[segment] = {}
        for name in CASES[segment]:
            stats = benchmark(module, name, baseline)
            kernels[segment][name] = stats
    measurements = {segment: chip_measure.measure(segment, models, 128, 0)
                    for segment, models in [('rne', CASES['rne']), ('tendon_bias', ('tendon',))]}
    return dict(target='trn2', G=1, kernels=kernels, measurements=measurements,
                methodology=dict(timing='1000 blocking execute calls after warmup; 128 rows per launch',
                                 fixed='median of 1000 time <- time launches',
                                 instructions='post-coloring BIR per launch, not utilization cycles',
                                 sbuf='union of allocated SB intervals per partition excluding runtime reserves'))
