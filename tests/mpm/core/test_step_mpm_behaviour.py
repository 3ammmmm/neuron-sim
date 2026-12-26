"""Public Sim trajectories, checked one step at a time against the float32 PIC reference.

Each device frame is compared with a reference replay of one step from the device's own previous
frame. The tests do not compare a whole multi-step trajectory against an independently advanced one.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher
from neuron_sim.mpm.core import step_mpm
from neuron_sim.runtime.step_extension import read_state
from neuron_sim.sim import Sim
from neuron_sim.mpm.core import mpm_step_state as state
from tests.mpm.core.test_mpm_step_entry import _check, _reference, _scene


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def launches(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    calls = []
    original = _conv.Kernel.simulate_batch
    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            from tests.support.compiled import compile_trn2

        def launch(kernel, *args):
            if kernel.segment != 'mpm_step_entry':
                return original(kernel, *args)
            assert kernel.sbuf_peak <= _conv.CAPACITY
            calls.append(kernel.segment)
            if request.param == 'nki':
                with simulator_only():
                    return original(kernel, *args)
            folder = tmp_path_factory.mktemp('step_mpm')
            path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(path).stat().st_size
            assert size > 0
            for name, array in zip(kernel.output_names, outputs, strict=True):
                shape, dtype = kernel.layout[name]
                assert array.shape == (128, 1, *shape)
                assert array.dtype == (np.float32 if dtype == np.float32 else np.int32)
                if dtype == np.bool_:
                    assert np.isin(array, [0, 1]).all()
            return outputs

        patch.setattr(_conv.Kernel, 'simulate_batch', launch)
        yield calls


def _sim(nenv, count):
    xml = f'''<mujoco><option timestep=".0625" gravity="0 0 -1"/>
    <custom><numeric name="mpm_nparticle" data="{count}"/><numeric name="mpm_grid_shape" data="3 2 2"/>
    <numeric name="mpm_nneighbor" data="8"/></custom>
    <worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
    return Sim(xml, nenv=nenv, device='sim')


def _frame(sim):
    layout = state.build(sim._model, sim._data.nenv, np.float32)
    _, _, source = _scene(sim._data.nenv)
    values = {}
    for name, shape in layout.shapes.items():
        value = getattr(source, name)
        if layout.axes[name][1:2] == ('particle',):
            value = value[:, :shape[1]]
        values[name] = value.copy()
    return layout, source.replace(**values)


def _advance(sim, layout, initial, launches):
    values = {name: getattr(initial, name).copy() for name in layout.shapes}
    for name in state.CLEAR:
        values[name].fill(7)
    step_mpm.enable(sim, values, layout.axes)
    values['particle_mass'].fill(0)
    frames, references = [], []
    previous = initial
    for step in (1, 2):
        before = len(launches)
        sim.step()
        assert len(launches) - before == (initial.nenv + 127) // 128
        segments = [record['segment'] for record in launcher.last_run()['steps']]
        assert segments[-1] == 'mpm_step_entry' and segments.count('mpm_step_entry') == 1
        assert_array_equal(sim.read('time')['time'], step * .0625)
        snapshot = read_state(sim)
        layout.validate(snapshot, layout.axes)
        actual = initial.replace(**snapshot)
        replay = _reference(sim._model, layout, previous)
        frames.append(actual)
        references.append(replay)
        previous = actual
    return layout, initial, frames, references


@pytest.fixture(scope='module')
def trajectory(launches):
    sim = _sim(129, 3)
    return _advance(sim, *_frame(sim), launches)


@pytest.mark.parametrize('index', [0, 1])
def test_commits(trajectory, index):
    layout, initial, frames, references = trajectory
    _check(layout, frames[index], references[index])
    for name in layout.read_only:
        assert_array_equal(getattr(frames[index], name), getattr(initial, name))


def test_shared_nodes(trajectory):
    _, _, (first, second), _ = trajectory
    assert_array_equal(first.node_index[0, 0], first.node_index[0, 1])
    assert first.grid_mass[0].sum() == 2.75
    assert_array_equal(first.grid_mass[:, 8:], 0)
    assert (second.grid_mass[:, 8:] > 0).all()


def test_inactive_and_outside(trajectory):
    _, initial, frames, _ = trajectory
    for frame in frames:
        assert not frame.neighbor_valid[:, 2].any()
        assert_array_equal(frame.slot_force[:, 2], 0)
        assert_array_equal(frame.particle_velocity[:, 2], initial.particle_velocity[:, 2])
        assert not frame.material_valid[1, 1]
        assert_array_equal(frame.grid_mass[1].sum(), initial.particle_mass[1, 0])


def test_history_ownership(trajectory):
    layout, initial, (first, second), references = trajectory
    assert not np.array_equal(first.deformation_gradient, initial.deformation_gradient)
    assert not np.array_equal(second.piola, first.piola)
    assert_array_equal(second.plastic_ratio, initial.plastic_ratio)
    assert_array_equal(second.affine, initial.affine)
    assert not np.array_equal(second.grid_mass[-1], second.grid_mass[0])
    swapped = second.replace(plastic_ratio=second.plastic_ratio[:, [1, 0, 2]])
    with pytest.raises(AssertionError, match='plastic_ratio'):
        _check(layout, swapped, references[1])


@pytest.mark.parametrize('field', ['grid_mass', 'grid_force', 'particle_position', 'deformation_gradient'])
def test_reject_stale_commit(trajectory, field):
    layout, _, (first, second), references = trajectory
    stale = second.replace(**{field: getattr(first, field)})
    with pytest.raises(AssertionError, match=field):
        _check(layout, stale, references[1])


@pytest.mark.parametrize(('nenv', 'active'), [(1, False), (7, True)])
def test_single_slot_multistep(launches, nenv, active):
    sim = _sim(nenv, 1)
    layout, initial = _frame(sim)
    initial.particle_valid.fill(active)
    if not active:
        initial.particle_mass.fill(np.nan)
    _, _, frames, references = _advance(sim, layout, initial, launches)
    for result, expected in zip(frames, references, strict=True):
        _check(layout, result, expected)
        if not active:
            for name in state.GRID:
                assert_array_equal(getattr(result, name), 0)
    if active:
        assert (frames[0].grid_mass[:, :4] > 0).all()
        assert_array_equal(frames[1].grid_mass[:, :4], 0)


def test_disabled_and_forward(launches):
    sim = _sim(1, 3)
    before = len(launches)
    sim.step()
    assert read_state(sim) == {}
    assert_array_equal(sim.read('time')['time'], .0625)
    layout, initial = _frame(sim)
    values = {name: getattr(initial, name) for name in layout.shapes}
    step_mpm.enable(sim, values, layout.axes)
    sim.forward()
    sim.step(0)
    assert len(launches) == before
    for name, value in read_state(sim).items():
        assert_array_equal(value, values[name])


def test_reset_restores_enabled_frame(launches):
    sim = _sim(3, 3)
    layout, initial = _frame(sim)
    values = {name: getattr(initial, name).copy() for name in layout.shapes}
    step_mpm.enable(sim, values, layout.axes)
    enabled = read_state(sim)
    sim.step()
    stepped = read_state(sim)
    assert not np.array_equal(stepped['deformation_gradient'], enabled['deformation_gradient'])
    sim.reset()
    for name, value in read_state(sim).items():
        assert_array_equal(value, enabled[name], err_msg=name)


def test_invalid_identity_atomic(launches):
    sim = _sim(1, 3)
    layout, initial = _frame(sim)
    initial.particle_id[0, 1] = initial.particle_id[0, 0]
    with pytest.raises(ValueError, match='identity'):
        step_mpm.enable(sim, {name: getattr(initial, name) for name in layout.shapes}, layout.axes)
    assert read_state(sim) == {}


def test_fiber_binding_not_silently_truncated(launches):
    _, layout, _ = _scene(1, fiber=True)
    with pytest.raises(NotImplementedError, match='fiber'):
        step_mpm.extension(layout)
