from statistics import median

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from tests.support.chip_probe import Probe
from tests.chip.constraint.test_constraint_limit_tendon import check_rows
from tests.constraint.contact_rows.test_constraint_contact_elliptic import BOX, _balls

pytestmark = pytest.mark.chip

CASES = {
    'constraint_contact_frictionless': ('constraints', ('constraints',)),
    'constraint_contact_pyramidal': ('constraints', ('humanoid', 'boxstack', 'constraints')),
    'constraint_contact_elliptic': (BOX, ('boxstack',)),
}


def fixture(segment, source, size):
    from tests.support import kernel_contract_checks as _testing

    if source != 'constraints':
        return _testing.fixture(segment, source, size, 42)
    scene = testing.model(source)
    states = testing.states(scene, size, 42)
    for dim in (1, 3, 4, 6):
        joint = scene.body(f'box_condim{dim}').jntadr[0]
        for state in states[::2]:
            state.qpos[scene.jnt_qposadr[joint] + 2] -= .81
    staged = testing.staged(scene, states, *_testing._stages(segment))
    model = loader.put_model(scene)
    return model, loader.put_data(scene, staged, model, np.float32)


def exercise(module, size, fixed=None):
    from tests.support import kernel_contract_checks as _testing

    source, models = CASES[module.BINDING.segment]
    segment = module.BINDING.segment
    model, data = fixture(segment, source, size)
    fields = module.BINDING.writes
    initial = {name: np.full_like(getattr(data, name), 7) for name in fields}
    data = data.replace(**initial)
    expected = launcher.run_segment(model, data, segment, device='reference')
    kernel = module.build(model)
    assert expected.efc_active[:, kernel.rows].any()
    state = launcher.run_segment(model, data, segment, device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    first = _testing.resident_view(model, state).read(*fields)
    check_rows(module, models[-1], model, first, expected, initial)
    probe = Probe(kernel)
    probe.view = _testing.resident_view(model, data)
    probe.launch()
    second = probe.view.read(*fields)
    for name, value in first.items():
        assert np.isfinite(value).all(), name
        assert value.tobytes() == second[name].tobytes(), name
    stats = probe.stats
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak, stats
    if fixed is not None:
        batches = size // 128
        steps = [probe.launch() for _ in range(1000 // batches)]
        times = [duration for step in steps for duration in step]
        launch = median(times)
        stats.update(model=source, launches=len(times), launches_per_step=batches, median_launch_us=launch,
                     fixed_us=fixed, fixed_fraction=fixed / launch, us_per_env_step=median(map(sum, steps)) / size)
    return stats


@pytest.mark.parametrize('module', CASES)
def test_empty_family(module):
    from tests.support import kernel_contract_checks as _testing

    module = _testing._module(module)
    segment = module.BINDING.segment
    model, data = _testing.fixture(segment, 'pendula', 7, 42)
    fields = (*module.BINDING.writes, 'time', 'subtree_com')
    state = launcher.run_segment(model, data, segment, device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    actual = _testing.resident_view(model, state).read(*fields)
    for name in fields:
        assert actual[name].tobytes() == getattr(data, name).tobytes(), name


def test_elliptic_after_friction_rows():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel as constraint_contact_elliptic

    module = constraint_contact_elliptic
    model, data = _balls(6, True, extra_rows=True)
    initial = {name: np.full_like(getattr(data, name), 7) for name in module.BINDING.writes}
    data = data.replace(**initial)
    expected = launcher.run_segment(model, data, module.BINDING.segment, device='reference')
    state = launcher.run_segment(model, data, module.BINDING.segment, device='trn')
    actual = _testing.resident_view(model, state).read(*initial)
    check_rows(module, '*', model, actual, expected, initial)
