from statistics import median

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from tests.support.chip_probe import Probe, inline
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

CASES = {
    'constraint_friction': ('constraints', 'quadratic_frictionloss'),
    'constraint_limit_joint': ('pendula', 'constraints', 'humanoid'),
    'constraint_limit_tendon': ('pendula', 'tendon'),
}


def check_rows(module, source, model, actual, expected, before):
    segment = module.BINDING.segment
    tolerances = chip_measure.metrics.Tolerances.load().for_model(source)
    layout = make_constraint_layout(model)
    owned = np.zeros(layout.nefc_max, dtype=bool)
    for family in layout.families:
        if family.name.startswith(segment.removeprefix('constraint_')):
            owned[family.rows] = True
    for name in module.BINDING.writes:
        value = actual[name]
        reference = getattr(expected, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype
        assert value[:, ~owned].tobytes() == before[name][:, ~owned].tobytes(), name
        discrete = reference.dtype.kind in 'biu'
        floor, tolerance = (0., 0.) if discrete else tolerances.lookup(segment, name, 'chip')
        target = reference[:, owned]
        if not discrete:
            target = target.astype(np.float64)
        result = chip_measure.metrics.check_array(name, value[:, owned], target, floor, tolerance, np.float32,
                                                  exact_int=discrete)
        assert result.ok, result.line()


def exercise(module, size, fixed=None):
    from tests.support import kernel_contract_checks as _testing

    segment = module.BINDING.segment
    source = CASES[segment][0]
    model, data = _testing.fixture(segment, source, size, 42)
    initial = {name: np.full_like(getattr(data, name), 7) for name in module.BINDING.writes}
    data = data.replace(**initial)
    expected = launcher.run_segment(model, data, segment, device='reference')
    state = launcher.run_segment(model, data, segment, device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    first = _testing.resident_view(model, state).read(*module.BINDING.writes)
    del state
    probe = Probe(module.build(model))
    probe.view = _testing.resident_view(model, data)
    probe.launch()
    second = probe.view.read(*probe.kernel.writes)
    for name, value in first.items():
        assert np.isfinite(value).all(), name
        assert value.tobytes() == second[name].tobytes(), name
    check_rows(module, source, model, first, expected, initial)
    stats = probe.stats
    assert 0 < stats['sbuf_bytes_per_partition'] <= stats['build_sbuf_bytes_per_partition']
    if fixed is not None:
        batches = size // 128
        steps = [probe.launch() for _ in range(1000 // batches)]
        times = [duration for step in steps for duration in step]
        launch = median(times)
        stats.update(model=source, launches=len(times), launches_per_step=batches, median_launch_us=launch,
                     fixed_us=fixed, fixed_fraction=fixed / launch, us_per_env_step=median(map(sum, steps)) / size)
    return stats


def ball_atan2():
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_limit_joint import kernel as constraint_limit_joint

    context = _conv.Context(1)
    source = context.temp(1, 4)
    unit, norm = constraint_limit_joint._normalize(context, source)
    context.release(norm)
    axis, sine = constraint_limit_joint._normalize(context, unit.cols(1, 3))
    angle = constraint_limit_joint.emit_atan2(context, sine, unit.cols(0))
    targets = (sine.ref(), unit.cols(0).ref(), angle.ref())
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    context.instructions['DMA'] += 1 + len(targets)

    @nki.jit
    def angles(data):
        buffers = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=buffers[0], src=data)
        constraint_limit_joint.execute_ops(buffers, ops)
        outputs = []
        for target in targets:
            result = nl.ndarray((128, 1, 1, 1), nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=_conv._view(buffers, target))
            outputs.append(result)
        return tuple(outputs)

    model, data = _testing.fixture('constraint_limit_joint', 'pendula', 128, 42)
    addresses = constraint_limit_joint.slots(model).ball_qpos[0]
    quat = data.qpos[:, addresses].copy().reshape(128, 1, 1, 4)
    sine, cosine, angle = Probe(inline('ball_atan2', context, angles, quat)).run(quat)
    error = np.abs(angle - np.arctan2(sine.astype(np.float64), cosine.astype(np.float64)))
    return dict(model='pendula', samples=error.size, max_abs_rad=float(error.max()),
                p99_abs_rad=float(np.percentile(error, 99)))


@pytest.mark.parametrize('joint,tendon,loss', [('false', 'false', 0), ('true', 'false', 0),
                                                ('false', 'true', 0), ('true', 'true', 1)])
def test_resident_chain(joint, tendon, loss):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_friction import kernel as constraint_friction

    source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body>
        <joint name="slide" type="slide" limited="{joint}" range="-1 1" frictionloss="{loss}"/>
        <geom size=".1"/></body></worldbody><tendon>
        <fixed limited="{tendon}" range="-1 1" frictionloss="{loss}">
        <joint joint="slide" coef="2"/></fixed></tendon></mujoco>''')
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, 129, np.float32)
    data.qpos[:, 0] = np.resize([0., -.75, 1.5, -1.5, .75], data.nenv)
    data.ten_length[:] = 2 * data.qpos
    data.ten_J.fill(2)
    data.time[:] = np.arange(data.nenv)
    fields = constraint_friction.BINDING.writes
    for index, name in enumerate(fields):
        array = getattr(data, name)
        pattern = np.arange(array.size).reshape(array.shape) + index
        array[:] = pattern % 2 if name == 'efc_active' else pattern % 13 + 1
    references = []
    expected = data
    for module in map(_testing._module, CASES):
        expected = launcher.run_segment(model, expected, module.BINDING.segment, device='reference')
        references.append(expected)
    view = _testing.resident_view(model, data.replace(time=np.zeros_like(data.time)))
    view.write(time=data.time)
    guards = ('time', 'efc_type', 'efc_id', 'qpos', 'ten_length', 'ten_J')
    before = {name: getattr(data, name) for name in fields}
    for module, expected in zip(map(_testing._module, CASES), references, strict=True):
        state = launcher.run_segment(model, view._data, module.BINDING.segment, device='trn')
        assert state is view._data and launcher.last_run()['executed'] == 'chip'
        actual = view.read(*fields, *guards)
        check_rows(module, 'slide', model, actual, expected, before)
        for name in guards:
            np.testing.assert_array_equal(actual[name], getattr(data, name), strict=True)
        before = actual
