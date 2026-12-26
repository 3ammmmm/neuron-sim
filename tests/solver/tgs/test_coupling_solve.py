"""Same-step load consumption and a single TGS state transition."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.step_extension import StepExtension, bind_batch, enable, read_state, with_extensions
from neuron_sim.runtime.extension.step_physics_hooks import Implementation, coupled_acceleration, tgs
from neuron_sim.sim import Sim
from neuron_sim.types import Binding
from tests.runtime.extension.test_position_material import CONTACT, XML, names
from tests.runtime.test_step_extension_physics import DRIVEN
from tests.runtime.test_step_extension_behaviour import SOLVE

LOAD = Binding('velocity_load', ('qvel', 'qfrc_applied', 'turn'), ('qfrc_coupling', 'turn'))


def _load(model, data):
    return data.replace(qfrc_coupling=data.qvel.copy(), turn=data.turn + model.stat['turn.increment'])


def _build(model, G=1):
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.solver.tgs.tgs_resident_plan import _leaf

    def emit(context, data):
        return dict(qfrc_coupling=context.binary('copy', data.qvel),
                    turn=context.binary('offset', data.turn, model.stat['turn.increment']))

    return _leaf(model, LOAD.segment, LOAD.reads, emit, {'turn': _resident_plan.Tensor((model.nv,))})


ADVANCE = StepExtension(LOAD, 'advance', tuple(FieldSpec(name, ('nv',), 'real', 'advance', name)
                                              for name in LOAD.writes), static_config=(('turn.increment', 1.),),
                        implementation=Implementation(LOAD, _load, _build))
COUPLING = replace(ADVANCE, phase='coupling')


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_current_load(device):
    sim = Sim(XML, 7, device)
    enable(sim, COUPLING, coupled_acceleration())
    applied = np.full((7, 1), 2., np.float32)
    wrench = np.zeros((7, 2, 6), np.float32)
    wrench[:, 1, 2] = 1.
    sim.write(qfrc_applied=applied, xfrc_applied=wrench)
    for turn, speed in enumerate((4., 0.), 1):
        sim.write(qvel=np.full_like(applied, speed))
        sim.forward()
        np.testing.assert_array_equal(sim.read('qacc')['qacc'], 3.)
        np.testing.assert_array_equal(read_state(sim)['turn'], turn - 1)
        sim.step()
        order = names()
        assert order.count('velocity_load') == 1 and 'acceleration' not in order
        assert order.index('com_vel') < order.index('velocity_load') < order.index('coupled_acceleration')
        state = read_state(sim)
        np.testing.assert_array_equal(state['turn'], turn)
        np.testing.assert_array_equal(state['qfrc_coupling'], speed)
        result = sim.read('qacc', 'qfrc_smooth', 'qfrc_applied', 'xfrc_applied', 'qvel')
        np.testing.assert_array_equal(result['qacc'], 3. + speed)
        np.testing.assert_array_equal(result['qfrc_smooth'], 3. + speed)
        np.testing.assert_array_equal(result['qvel'], speed + .5 * (3. + speed))
        np.testing.assert_array_equal(result['qfrc_applied'], applied)
        np.testing.assert_array_equal(result['xfrc_applied'], wrench)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_joint_step(device):
    sim = Sim(CONTACT, 1, device)
    enable(sim, tgs(substeps=2, iterations=3))
    sim.write(qpos=np.array([[1.]], np.float32), qvel=np.array([[2.]], np.float32))
    for turn in (1, 2):
        before = sim.read('qpos', 'qvel', 'act', 'time', 'qacc_warmstart')
        sim.forward()
        for name, value in sim.read(*before).items():
            np.testing.assert_array_equal(value, before[name])
        sim.step()
        order = names()
        assert order.count('tgs_integrated_solve') == 1
        assert 'newton_islands' not in order and not any(name.startswith('integrate_') for name in order)
        result = sim.read(*plan.JOINT.writes)
        np.testing.assert_array_equal(result['time'], .5 * turn)
        np.testing.assert_array_equal(result['qpos'], 1. + turn)
        np.testing.assert_array_equal(result['qvel'], 2.)
        np.testing.assert_array_equal(result['qacc_warmstart'], result['qacc'])
        assert result['solver_niter'].max() == 6


def test_config_isolation():
    sim = Sim(XML)
    first, second = [with_extensions(sim._model, tgs(iterations=count)) for count in (1, 3)]
    data = bind_batch(first, sim._data)
    with pytest.raises(ValueError, match='another model'):
        bind_batch(second, data)
    for model, expected in ((second, 3), (first, 1)):
        result = launcher.run_plan(model, sim._data, device='reference', nstep=1)
        assert result.solver_niter.max() == expected


def test_stateless_batch_can_gain_history():
    from neuron_sim.actuation.drives.step_general_drive import with_general_drive

    sim = Sim(DRIVEN)
    first, second = (with_general_drive(sim._model) for _ in range(2))
    data = bind_batch(first, sim._data)
    assert data is sim._data and bind_batch(second, data) is data
    configured = with_extensions(second, COUPLING, coupled_acceleration())
    batch = bind_batch(configured, data, turn=np.full((1, 1), 3., np.float32))
    result = launcher.run_plan(configured, batch, device='reference')
    np.testing.assert_array_equal(result.turn, 4.)
    with pytest.raises(ValueError, match='another model'):
        bind_batch(second, result)


@pytest.mark.parametrize('option', ['static_config', 'implementation'])
def test_local_stateless_binding_is_owned(option):
    sim = Sim(XML)
    item = replace(tgs(), **{option: None if option == 'implementation' else ()})
    if item.implementation is not None:
        item = replace(item, implementation=replace(item.implementation, simulate_config=None))
    first, second = (with_extensions(sim._model, item) for _ in range(2))
    with pytest.raises(ValueError, match='another model'):
        bind_batch(second, bind_batch(first, sim._data))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_activation(device):
    sim = Sim(DRIVEN, 1, device)
    enable(sim, tgs())
    sim.write(ctrl=np.array([[2.]], np.float32))
    sim.forward()
    np.testing.assert_array_equal(sim.read('act')['act'], 0.)
    sim.step(2)
    np.testing.assert_array_equal(sim.read('act')['act'], 2.)
    np.testing.assert_array_equal(sim.read('time')['time'], 1.)
    assert names().count('tgs_integrated_solve') == 2


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('threshold,expected', [(0., .75), (2., .0625)])
def test_tgs_runtime_parameters(device, threshold, expected):
    sim = Sim(CONTACT.replace('size="0.1"', 'size="0.125"'), 1, device)
    enable(sim, tgs(restitution=.75, threshold=threshold))
    sim.write(qpos=np.array([[.09375]], np.float32), qvel=np.array([[-1.]], np.float32))
    sim.step()
    actual = sim.read('qvel', 'qfrc_constraint', 'qpos')
    np.testing.assert_array_equal(actual['qvel'], expected)
    np.testing.assert_array_equal(actual['qpos'], .09375 + .5 * expected)
    np.testing.assert_array_equal(actual['qfrc_constraint'], 2 * (1 + expected))


@pytest.mark.parametrize('items', [
    (COUPLING,), (coupled_acceleration(),), (ADVANCE, coupled_acceleration()),
    (tgs(), SOLVE), (tgs(), StepExtension(Binding('move', (), ('qpos', 'qvel', 'time')), 'integrated')),
    (StepExtension(replace(plan.JOINT, writes=plan.JOINT.writes[:-1]), 'solve_integrate'),),
    (StepExtension(plan.JOINT, 'solve'),), (StepExtension(plan.JOINT, 'integrated'),),
    (replace(COUPLING, binding=replace(LOAD, reads=())), coupled_acceleration()),
    (replace(COUPLING, implementation=None, binding=replace(LOAD, reads=('qfrc_coupling',))), coupled_acceleration()),
    (replace(COUPLING, implementation=None, binding=replace(LOAD, writes=(*LOAD.writes, 'qfrc_applied'))),
     coupled_acceleration()),
])
def test_invalid(items):
    with pytest.raises(ValueError):
        with_extensions(Sim(XML)._model, *items)


@pytest.mark.parametrize('phase', ['pre_step', 'coupling'])
def test_load_must_be_current(phase):
    field = FieldSpec('load_copy', ('nv',), 'real', 'advance', 'load_copy')
    reader = StepExtension(Binding('copy_load', ('qfrc_coupling',), ('load_copy',)), phase, (field,))
    model = Sim(XML)._model
    with pytest.raises(ValueError, match='qfrc_coupling before production'):
        with_extensions(model, reader, COUPLING, coupled_acceleration())
    with_extensions(model, coupled_acceleration(), COUPLING, replace(reader, phase='coupling'))


def test_missing_implementation():
    sim = Sim(XML)
    enable(sim, replace(COUPLING, implementation=None), coupled_acceleration())
    with pytest.raises(launcher.MissingSegment, match='velocity_load'):
        sim.step()
    assert launcher.last_run() is None
