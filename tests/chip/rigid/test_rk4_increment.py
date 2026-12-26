import hashlib
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.integrators.rk4_increment import rk4_increment
from tests.support.chip_probe import Probe
from tests.rigid.integrators.test_rk4_final_increment import _final_state, _wrapper
from tests.rigid.integrators import test_rk4_final_increment_replay as replay

packet = replay.packet
pytestmark = [pytest.mark.parametrize('packet', [128, 129], indirect=True, scope='module'), pytest.mark.chip]


def _probe(model, group, swapped=False):
    from neuron_sim.runtime import conv as _conv
    context = _conv.Context(group)
    if swapped:
        issue = context.issue

        def swap_weights(op, dst, left, right=None):
            if op == 'scale':
                right = {1 / 6: 1 / 3, 1 / 3: 1 / 6}.get(right, right)
            issue(op, dst, left, right)

        context.issue = swap_weights
    with patch.object(_conv, 'Context', return_value=context):
        function, peak = _wrapper(model, group)
    context.instructions['DMA'] += len(replay.RATES) + len(replay.FIELDS)
    kernel = _conv.Kernel('rk4_final_increment', replay.RATES, replay.FIELDS, group,
                          context.instructions, peak, function, tuple(context.shapes[:3]))
    probe = Probe(kernel)
    assert probe.stats['neff_bytes'] > 0
    assert max(peak, probe.stats['sbuf_bytes_per_partition']) <= _conv.CAPACITY
    assert probe.shapes == [(128, group, 1, width) for width in (model.nv, model.nv, model.na)]
    return probe


@pytest.fixture(scope='module')
def batch(packet):
    from tests.support import kernel_contract_checks as _testing
    path = packet / 'inputs.npz'
    with np.load(path, allow_pickle=False) as inputs:
        model = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': inputs['mjb'].tobytes()})
        initial = {name: inputs[name] for name in replay.FIELDS}
        rates = tuple(inputs[name] for name in replay.RATES)
        group = int(inputs['group'])
    nenv = len(initial['act'])
    assert all(np.any(field) for field in initial.values())
    assert group == (nenv + 127) // 128
    probe = _probe(model, group)
    report = dict(nenv=nenv, G=group, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  timestep=model.opt.timestep, compile=probe.stats, cases={})

    def run(case, derivatives, *, swapped=False, poison=False):
        device = probe
        if swapped:
            device = _probe(model, group, swapped=True)
            report['swapped_compile'] = device.stats
        lanes = np.arange(128 * group) % nenv
        args = []
        for field in derivatives:
            packed = field[lanes]
            if poison:
                packed[nenv:] = -123.5
            args.append(packed.reshape(128, group, 4, -1))
        device.bind(*args)
        launches = device.launch()
        outputs = device.read()
        launches.extend(device.launch())
        assert len(launches) == 2
        for first, second in zip(outputs, device.read(), strict=True):
            np.testing.assert_array_equal(first.view('u4'), second.view('u4'))
        increments = tuple(out.reshape(len(lanes), -1)[:nenv] for out in outputs)
        reference = rk4_increment(*derivatives, model.opt.timestep)
        actual = _final_state(model, initial, increments)
        expected = _final_state(model, initial, reference)
        errors = {}
        for name, got, want in zip(replay.FIELDS, increments, reference, strict=True):
            assert got.shape == want.shape and got.dtype == want.dtype == np.float32
            assert np.isfinite(got).all()
            errors[name] = dict(increment_max_abs=float(np.abs(got - want).max()),
                                state_max_abs=float(np.abs(actual[name] - expected[name]).max()))
            if swapped:
                with pytest.raises(AssertionError, match=rf'^{name}: .* > .*') as mismatch:
                    _testing.assert_kernel_fields('integrate_rk4', 'actuator', actual, {name: expected[name]})
                errors[name]['rejection'] = str(mismatch.value).splitlines()[0]
            else:
                _testing.assert_kernel_fields('integrate_rk4', 'actuator', actual, {name: expected[name]})
                np.testing.assert_array_equal(got, want)
        report['cases'][case] = dict(chip_launch_us=launches, errors=errors)
        return increments

    yield rates, run


@pytest.mark.parametrize('stage', range(4))
def test_isolated_weight(batch, stage):
    rates, run = batch
    isolated = [np.zeros_like(field) for field in rates]
    for target, source in zip(isolated, rates, strict=True):
        target[:, stage] = source[:, stage]
    position, velocity, activation = run(f'k{stage + 1}', isolated)
    assert all(np.any(field) for field in (position, velocity, activation))
    assert not np.array_equal(position, velocity)


def test_zero_derivatives(batch):
    rates, run = batch
    for increment in run('zero', [np.zeros_like(field) for field in rates]):
        assert not np.any(increment)


def test_environment_isolation(batch):
    rates, run = batch
    original = run('mixed', rates)
    changed = [field.copy() for field in rates]
    for field in changed:
        field[-1, 2] += 8
    perturbed = run('last_row', changed)
    for before, after in zip(original, perturbed, strict=True):
        np.testing.assert_array_equal(before[:-1].view('u4'), after[:-1].view('u4'))
        assert np.all(before[-1] != after[-1])
    if len(rates[0]) % 128:
        for before, after in zip(original, run('padding', rates, poison=True), strict=True):
            np.testing.assert_array_equal(before.view('u4'), after.view('u4'))


def test_swapped_endpoint_half_weights(batch):
    rates, run = batch
    run('swapped', rates, swapped=True)
