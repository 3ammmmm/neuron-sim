import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry, projected


def test_drive_thermal_derates_force_in_step():
    constants = dict(lower=np.float32(-3), upper=np.float32(3), ambient=np.float32(25), capacity=np.float32(10),
                     conductance=np.float32(.5), loss_coeff=np.float32(.1), onset=np.float32(60),
                     cutoff=np.float32(120))
    temperature = np.full((NENV, 3), 70, np.float32)
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_thermal', **constants),),
                                 initial={'drive_thermal_temperature': temperature}))
    sim.step()
    expected = ops.reference('drive_thermal')(temperature, before['actuator_force'], TIMESTEP, **constants)
    solver = sim.solver('actuation')
    state = solver.read()
    assert_array_equal(state['drive_thermal_temperature'], expected.temperature)
    assert_array_equal(state['drive_thermal_heat'], expected.heat)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    solver.reset()
    assert_array_equal(solver.read('drive_thermal_temperature')['drive_thermal_temperature'], temperature)


def test_drive_thermal_takes_a_scene_table_and_keeps_force_on_unrecorded_slots():
    """A table from scene_drive_thermal fits the insert: ``enabled`` goes in as a constant, so the
    actuator without a thermal record passes its law force through and keeps its temperature."""
    from neuron_sim.actuation.drives.scene_drive_thermal import DriveThermal, load_drive_thermal

    record = DriveThermal(lower=-3, upper=3, ambient=25, capacity=10, conductance=.5, loss_coeff=.1, onset=60,
                          cutoff=120, temperature=70)
    table = load_drive_thermal(('a0', 'b', 'a1'), {'a0': record, 'a1': record}, NENV).inputs
    constants = {key: getattr(table, key) for key in ('lower', 'upper', 'ambient', 'capacity', 'conductance',
                                                      'loss_coeff', 'onset', 'cutoff', 'enabled')}
    assert not table.enabled[:, 1].any()
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_thermal', **constants),),
                                 initial={'drive_thermal_temperature': table.temperature}))
    sim.step()
    expected = ops.reference('drive_thermal')(table.temperature, before['actuator_force'], TIMESTEP, **constants)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected.actuator_force)
    assert_array_equal(after['actuator_force'][:, 1], before['actuator_force'][:, 1])
    assert_array_equal(after['qfrc_actuator'], projected(before, expected.actuator_force))
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_thermal_temperature'], expected.temperature)
    assert_array_equal(state['drive_thermal_temperature'][:, 1], table.temperature[:, 1])
