from statistics import median

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.runtime.diagnostics.check_state import static as contract
from neuron_sim.runtime.diagnostics.check_state import reference as numpy_ref
from tests.support.chip_probe import SIZES, Probe, empty_launch
from tests.runtime.diagnostics.test_check_state import mixed
from tests.rigid.core.test_inverse import MODELS

pytestmark = pytest.mark.chip


def test_binding_identity():
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    assert check_state.BINDING is numpy_ref.BINDING is contract.BINDING


@pytest.mark.parametrize('name', ['pendula', 'humanoid'])
@pytest.mark.parametrize('size,group', [(1, 1), (7, 1), (7, 4), (129, 1), (129, 4), (128, 1), (1024, 1)])
def test_mixed_flags(name, size, group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    model, data = mixed(name, size)
    original = data.flags.copy()
    expected = numpy_ref.run(model, data).flags
    kernel = check_state.build(model, group)
    actual = _testing._outputs(model, data, kernel, 'trn')['flags']
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(data.flags, original)


def test_padding():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    _testing.check_padding('check_state', 'pendula', device='trn')
    model, data = mixed('humanoid', 129)
    padded, valid = layout.pad(data, 4)
    padded.qpos[~valid] = np.nan
    padded.flags[~valid] = -1
    result = _testing._outputs(model, padded, check_state.build(model, 4), 'trn')
    np.testing.assert_array_equal(result['flags'][valid], numpy_ref.run(model, data).flags, strict=True)


def test_no_dofs():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 7, dtype=np.float32)
    data.flags[:] = np.arange(7) | (1 << 30)
    result = _testing._outputs(model, data, check_state.build(model), 'trn')
    np.testing.assert_array_equal(result['flags'], data.flags, strict=True)


@pytest.mark.parametrize('name', ['pendula', 'humanoid'])
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity('check_state', name, group, device='trn') > 0


def test_against_reference():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference('check_state', 'humanoid', 7, 4, 19, device='trn')


def benchmark(segment, baseline=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
    from neuron_sim.rigid.core.inverse import kernel as inverse

    KERNELS = {'inverse': inverse, 'check_state': check_state}
    runs = {}
    for size in SIZES:
        model, data = _testing.fixture(segment, 'pendula', size, 42)
        if not runs:
            probe = Probe(KERNELS[segment].build(model))
        reference = launcher.run_segment(model, data, segment, device='reference')
        probe.view = _testing.resident_view(model, data)
        probe.launch()
        first, = probe.read()
        probe.launch()
        second, = probe.read()
        field, = probe.kernel.writes
        assert np.isfinite(first).all() and first.tobytes() == second.tobytes()
        _testing.assert_kernel_fields(segment, 'pendula', {field: first}, {field: getattr(reference, field)})
        batches = size // 128
        run = runs[str(size)] = dict(launches_per_step=batches)
        if baseline is not None:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            run.update(launches=len(times), median_launch_us=launch, fixed_us=baseline,
                       fixed_fraction=baseline / launch, us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


def measure():
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
    from neuron_sim.rigid.core.inverse import kernel as inverse
    from tests.support import segment_chip_measure as chip_measure

    KERNELS = {'inverse': inverse, 'check_state': check_state}
    baseline = empty_launch()
    kernels = {name: benchmark(name, baseline) for name in KERNELS}
    measurements = {name: chip_measure.measure(name, MODELS, 128, 0) for name in KERNELS}
    for result in measurements.values():
        assert result['chip'] and not any('reason' in case for case in result['cases']), result
    return dict(target='trn2', model='pendula', G=1, kernels=kernels, measurements=measurements,
                methodology=dict(timing='1000 warmed blocking executes; median step total divided by nenv',
                                 fixed='median of 1000 time <- time launches; independent baseline',
                                 instructions='post-coloring BIR per launch; unused engines count zero',
                                 sbuf='union of allocated SB intervals per partition excluding runtime reserves'))
