"""Bitwise checks against the original plan and independent segment launches.
"""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader, plan
from tests.support import fixtures as testing


def _case(name, size):
    source = testing.model(name)
    model = loader.put_model(source)
    data = loader.put_data(source, testing.states(source, size, 317), model, np.float32)
    return model, data


def _run(model, data, names):
    for name in names:
        data = launcher.run_segment(model, data, name, device='sim')
    return data


def _bits(expected, actual, fields):
    for field in fields:
        left, right = getattr(expected, field), getattr(actual, field)
        if left is not right:
            assert left.shape == right.shape and left.dtype == right.dtype, field
            assert left.tobytes() == right.tobytes(), field


@pytest.mark.simulator
@pytest.mark.parametrize('name,size', [('humanoid', 1), ('pendula', 7), ('tendon', 129), ('constraints', 3)])
def test_forward(name, size):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_smooth
    from tests.support import kernel_contract_checks as _testing

    model, data = _case(name, size)
    steps = plan.build_plan(model, through='acceleration').steps
    smooth = [step.name for step in steps if step.group in ('position', 'velocity', 'acceleration')]
    deferred = [step.name for step in steps if step.group in ('collision', 'constraints')]
    assert tuple(smooth) == fused_smooth.segments(model)
    if name == 'constraints':
        order = [step.name for step in steps]
        assert order.index('com_vel') < order.index('constraint_assemble')
    kernel = fused_smooth.build(model)
    assert 0 < kernel.live_peak == kernel.sbuf_peak <= _conv.CAPACITY
    leaves = [fused_smooth.MODULES[segment].build(model) for segment in smooth]
    fields = tuple(dict.fromkeys(field for leaf in leaves for field in (
        leaf.writes if leaf.output_names is None else leaf.output_names) if field != '_empty'))
    assert kernel.output_names == kernel.writes == fields
    assert set(fields) <= set(fused_smooth.BINDING.writes)
    expected = _run(model, data, smooth)
    with _testing.simulator_only():
        actual = _run(model, data, ['fused_smooth'])
    _bits(expected, actual, layout.table(model))
    _bits(data, actual, set(layout.table(model)) - set(fields))
    assert np.isfinite(actual.qacc_smooth).all()
    if deferred:
        original = _run(model, data, [step.name for step in steps])
        reordered = _run(model, actual, deferred)
        _bits(original, reordered, layout.table(model))


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['pendula', 'tendon'])
def test_tendon_path_outputs(name):
    from neuron_sim.rigid.tendons import tendon_path_from_pose as _tendon_path_from_pose
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.runtime.fused import fused_smooth
    from tests.support import kernel_contract_checks as _testing

    model, data = _case(name, 7)
    paths = _tendon_path_from_pose.build(model)
    data = data.replace(**{field: np.full_like(getattr(data, field), 73) for field in paths.writes})
    posed = _run(model, data, ['kinematics', 'com_pos'])
    expected = paths.simulate(posed)
    leaf = tendon.build(model)
    separate = leaf.simulate(posed)
    kernel = fused_smooth.build(model)
    assert set(paths.writes) <= set(leaf.output_names) <= set(kernel.output_names)
    assert not set(paths.writes).intersection(kernel.input_names)
    with _testing.simulator_only():
        outputs = dict(zip(kernel.output_names, kernel.simulate_batch(*next(kernel.batches(data))), strict=True))
    _bits(expected, separate, paths.writes)
    for field in leaf.output_names:
        reference = getattr(separate, field)
        assert outputs[field].dtype == reference.dtype, field
        assert outputs[field][:data.nenv].tobytes() == reference.tobytes(), field
    counts = expected.ten_wrapnum
    assert np.all(counts >= 0)
    np.testing.assert_array_equal(expected.ten_wrapadr, counts.cumsum(axis=1) - counts)
    used = counts.sum(axis=1)
    assert np.all(used <= 2 * model.nwrap)
    if name == 'pendula':
        assert not used.any()
    else:
        np.testing.assert_array_equal(counts, np.broadcast_to(model.tendon_num, counts.shape))
    for env, end in enumerate(used):
        objects = expected.wrap_obj[env].reshape(-1)
        points = expected.wrap_xpos[env].reshape(-1, 3)
        assert np.all(objects[:end] == -1)
        assert np.isfinite(points[:end]).all()
        if end:
            np.testing.assert_array_equal(points[:end], posed.site_xpos[env, model.wrap_objid])
        assert not objects[end:].any() and not points[end:].any()


@pytest.mark.simulator
def test_empty_plan(monkeypatch):
    from neuron_sim.runtime.fused import fused_smooth

    model, data = _case('tendon', 1)
    monkeypatch.setattr(plan, 'build_plan', lambda model, through: plan.Plan([]))
    kernel = fused_smooth.build(model)
    assert kernel.reads == kernel.writes == () and kernel.sbuf_peak == 0
    _bits(data, kernel.simulate(data), layout.table(model))


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_smooth

    model, _ = _case('humanoid', 1)
    peak = fused_smooth.sbuf_bytes(model)
    assert fused_smooth.sbuf_bytes(model, 2) == 2 * peak
    assert peak < sum(fused_smooth.MODULES[name].build(model).sbuf_peak for name in fused_smooth.segments(model))
    output_bytes = sum(layout.bytes_per_partition(layout.table(model)[field], model, 1)
                       for field in fused_smooth.build(model).writes)
    with pytest.raises(_conv.CapacityError):
        fused_smooth.build(model, _conv.CAPACITY // output_bytes + 1)
