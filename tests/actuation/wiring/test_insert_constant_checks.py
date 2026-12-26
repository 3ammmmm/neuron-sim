"""Attach-time checks of drive chain insert constants.

Each insert below refuses, when the step is declared, the constants its operator would refuse at the first
step (or, worse, accept and turn into wrong or zero forces). The error is ``ns.errors.OptionsError`` and names
the insert and the constant.
"""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import actuation, ops
from neuron_sim.actuation.wiring import chain
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_drive_lag import NENV, case

MODEL = SimpleNamespace(nu=3, nv=2, opt=SimpleNamespace(timestep=0.01))
F = np.float32
R, L, K = np.array([1.5, 2, 1], F), np.array([.02, 0, .005], F), np.array([.5, .3, .4], F)
WINDING = dict(resistance=R, inductance=L, torque_constant=K, voltage_limit=np.array([2, 3, 2], F),
               current_limit=np.array([1.5, 1, 2], F))
ELASTIC = dict(gear=np.array([2, 1, -1.5], F), rotor_inertia=np.array([.05, .1, .08], F),
               stiffness=np.array([40, 30, 50], F), damping=np.array([.5, .4, .6], F),
               motor_range=np.array([[-3, 3], [-2, 2], [-4, 4]], F))
FRICTION = dict(stiffness=np.array([200, 150, 300], F), static_friction=np.array([.4, .3, .5], F),
                dynamic_friction=np.array([.3, .2, .4], F), stribeck_velocity=np.array([.1, .2, .1], F),
                viscous=np.array([.05, .02, .01], F))
BASELINE = np.array([[1.5, .5, .01], [2, .3, .02], [1, .4, 0]], F)
AXIS = np.tile(np.array([-2, 0, 2], F), (3, 1))

GOOD = {
    'motor_current': WINDING,
    'motor_power_off': dict(resistance=R, inductance=L, torque_constant=K, bus_voltage=F(2),
                            terminal_mode=np.array([0, 1, 1])),
    'motor_switch_cycle': dict(resistance=R, inductance=L, torque_constant=K, period=F(.004),
                               duty=np.array([.25, .5, .9], F)),
    'actuator_current_loop': dict(WINDING, bus_voltage=F(2.5), kp=F(4), ki=F(50), backcalc=F(10)),
    'actuator_flux_feedback': dict(resistance=R, inductance=L, voltage_limit=F(3), current_limit=F(2),
                                   nominal_flux=np.array([.5, .3, .4], F), reference_temperature=F(20),
                                   temperature_coeff=F(-.001), demag_onset=F(120), demag_coeff=F(.004),
                                   flux_range=np.array([[0, .6], [0, .4], [.1, .5]], F)),
    'drive_current_slew': dict(WINDING, rise=F(20), fall=F(40)),
    'current_gain_schedule': dict(resistance=R, inductance=L, torque_constant=K, voltage_limit=F(3),
                                  speed_grid=np.array([0, 1, 4], F), temperature_grid=np.array([20, 120], F),
                                  kp_table=np.array([[4, 3], [3, 2], [2, 1]], F),
                                  ki_table=np.array([[40, 30], [30, 20], [20, 10]], F)),
    'drive_speed_loop': dict(resistance=R, inductance=L, torque_constant=K, period=np.array([1, 2, 3]),
                             kp=np.array([2, 1, 3], F), ki=np.array([10, 0, 5], F), backcalc=F(4),
                             integral_limit=F(1), speed_limit=np.array([5, 4, 6], F),
                             voltage_limit=np.array([3, 2, 3], F), current_limit=np.array([1.5, 1, 2], F)),
    'drive_overload_budget': dict(rated_current=np.array([.5, 1, .8], F), peak_current=np.array([2, 3, 2.5], F),
                                  capacity=np.array([1, .5, 2], F), recovery=F(.5), torque_constant=K),
    'drive_thermal_cycles': dict(damage_curve=np.array([[0, 0], [10, .2], [50, 1]], F),
                                 current_curve=np.array([[0, 1], [1, .5], [2, 0]], F),
                                 current_limit=np.array([2, 1.5, 1], F), torque_constant=K),
    'current_feedback_range': dict(thresholds=np.array([[1, 2], [.75, 1.75], [1, 2]], F),
                                   zero=np.array([[13, 16], [17, 12], [13, 16]]),
                                   gain=np.array([[[6, 8], [2, 3]], [[8, 6], [3, 2]], [[6, 8], [2, 3]]], F),
                                   max_code=np.array([31, 29, 31]), kp=np.array([1.25, .875, 1], F),
                                   ki=np.array([2, 3, 2], F), voltage_limit=np.array([7, 6, 7], F),
                                   resistance=np.array([1, 1.5, 1], F), inductance=np.array([.25, .375, .25], F),
                                   torque_constant=K),
    'pneumatic_drive': dict(dead_volume=F(.002), piston_area=np.array([.003, .004, .005], F), inlet_area=F(3e-6),
                            exhaust_area=F(4e-6), supply_pressure=np.array([600000, 365000, 160000], F),
                            supply_temperature=F(340), exhaust_pressure=F(90000),
                            back_pressure=np.array([110000, 270000, 350000], F), ambient=F(293),
                            conductance=F(.01)),
    'winding_implicit_thermal': dict(resistance=R, inductance=L, torque_constant=K, reference_temperature=F(20),
                                     temperature_coefficient=F(.004), ambient=F(25),
                                     capacity=np.array([5, 8, 6], F), conductance=F(.5)),
    'drive_power': dict(group_slots=np.array([[0, 2], [1, -1]]), drive_budget=F(.05), regen_budget=F(.02)),
    'drive_dc_bus': dict(group_slots=np.array([[0, 2]]), capacity=np.array([.05], F), open_voltage=F(12),
                         resistance=F(.5), drive_budget=F(.3), regen_budget=F(.1), drive_efficiency=F(.9),
                         regen_efficiency=F(.8)),
    'drive_energy_store': dict(group_slots=np.array([[0, 1], [2, -1]]), capacity=np.array([.02, .01], F),
                               charge_limit=F(.5), discharge_limit=F(.8), charge_efficiency=F(.9),
                               discharge_efficiency=F(.85)),
    'drive_power_priority': dict(group_slots=np.array([[0, 2], [1, -1]]), drive_budget=F(.05),
                                 minimum_power=F(.01), priority=np.array([2, 1, 1])),
    'drive_source_polarization': dict(group_slots=np.array([[0, 1, 2]]), open_voltage=F(12), resistance=F(.4),
                                      polarization_resistance=F(.2), time_constant=F(.5), voltage_min=F(9),
                                      voltage_max=F(13), discharge_limit=F(.05), charge_limit=F(.02)),
    'regen_diversion': dict(group_slots=np.array([[0, 2]]), capacity=F(.03), charge_limit=F(.4), dump_limit=F(.2),
                            ambient=F(25), heat_capacity=F(5), conductance=F(.2), onset=F(80), cutoff=F(120)),
    'shared_current_limit': dict(lower=F(-3), upper=F(3), torque_constant=np.array([.5, .4, .5], F),
                                 group_slots=np.array([[0, 2], [1, -1]]), budget=F(.5)),
    'drive_parameter_drift': dict(baseline=BASELINE, bounds=np.stack([BASELINE * .5, BASELINE * 2], axis=-1),
                                  tau=np.full((3, 3), .5, F), sigma=np.full((3, 3), .05, F), inductance=L,
                                  voltage_limit=np.array([2, 3, 2], F), current_limit=np.array([1.5, 1, 2], F)),
    'series_elastic_drive': ELASTIC,
    'dual_encoder_elastic': dict(ELASTIC, zero=np.zeros((3, 2), F), gain=np.array([.5, .3, .4], F)),
    'drive_notch_response': dict(ELASTIC, center_hz=F(8), bandwidth_hz=F(3)),
    'overrunning_drive': dict(gear=ELASTIC['gear'], rotor_inertia=ELASTIC['rotor_inertia'],
                              direction=np.array([1, -1, 1], np.int8), torque_limit=np.array([2, 1.5, 3], F)),
    'drive_clutch_sync': dict(rotor_inertia=ELASTIC['rotor_inertia'], torque_limit=np.array([2, 1, 3], F),
                              rise=np.array([20, 30, 10], F), fall=np.array([40, 30, 20], F)),
    'reversible_drive_energy': dict(inertia=np.array([.02, .05, .01], F), gear=np.array([10, -4, 6], F),
                                    drive_efficiency=F(.8), backdrive_efficiency=F(.6), recovery_limit=F(.01)),
    'drive_backlash': dict(gap=np.array([.01, .02, 0], F), stiffness=np.array([300, 200, 100], F),
                           damping=np.array([2, 1, .5], F), forcerange=np.array([[-5, 5], [-4, 4], [-3, 3]], F)),
    'drive_presliding': FRICTION,
    'drive_reversal': dict(FRICTION, gap=np.array([.01, 0, .02], F)),
    'drive_end_cushion': dict(onset=np.array([[-.05, .05]] * 3, F), stiffness=np.full((3, 2), 100, F),
                              cubic=np.full((3, 2), 10, F), compression=np.full((3, 2), 2, F),
                              rebound=np.full((3, 2), 1, F)),
    'actuator_parallel_elastic': dict(stiffness=np.array([5, 0, 8], F), rest_length=F(-.05), preload=F(.1),
                                      force_min=F(-2), force_max=F(2)),
    'drive_power_efficiency': dict(drive_efficiency=F(.8), regen_efficiency=F(.9)),
    'drive_thermal': dict(lower=F(-3), upper=F(3), ambient=F(25), capacity=F(10), conductance=F(.5),
                          loss_coeff=F(.1), onset=F(60), cutoff=F(120)),
    'drive_smooth_allocation': dict(lower=F(-3), upper=F(3), rise=F(80), fall=F(80), weight=F(.1),
                                    change_weight=F(.5)),
    'action_slew_profile': dict(max_rate=F(20), max_accel=F(500)),
    'action_interpolation': dict(mode='smooth'),
    'control_packet_state': dict(timeout=F(.5), safe_ctrl=np.array([0, .1, -.1], F)),
    'drive_inverse_map': dict(speed=AXIS, command=AXIS,
                              torque=np.stack([np.outer([1.2, 1, .8], [-3, 0, 3]).astype(F)] * 3),
                              rise=F(50), fall=F(50)),
    'variable_ratio_drive': dict(rise=F(2), fall=F(3), lower=F(.5), upper=F(4), drive_efficiency=F(.9),
                                 regen_efficiency=F(.8),
                                 speed=np.array([[0, 1, 3, 6], [0, 2, 4, 8], [0, 1.5, 3, 7]], F),
                                 drive=np.array([[6, 5, 2, 0], [5, 4, 3, 0], [7, 6, 4, 0]], F),
                                 brake=np.array([[3, 4, 5, 6], [4, 5, 5, 7], [2, 3, 4, 5]], F)),
    'drive_flux_curve': dict(resistance=F(1.5), current_table=np.array([-4, -1, 1, 4], F),
                             flux_table=np.array([-.08, -.05, .05, .08], F), emf_constant=F(.05),
                             torque_constant=F(.05)),
    'drive_torque_ripple': dict(pole_pairs=np.array([4, 4, 2]), initial_phase=F(.3), orders=np.array([[1, 6]] * 3),
                                cogging_amplitude=np.full((3, 2), .01, F), cogging_phase=np.zeros((3, 2), F),
                                current_amplitude=np.full((3, 2), .02, F), current_phase=np.full((3, 2), .1, F)),
}

NAN, INF = F(np.nan), F(np.inf)
BAD = [
    ('drive_thermal_cycles', dict(current_limit=NAN), 'drive_thermal_cycles constant current_limit must be finite'),
    ('drive_thermal_cycles', dict(current_limit=F(-1)), 'drive_thermal_cycles constant current_limit must be finite '
                                                         'and nonnegative'),
    ('drive_thermal_cycles', dict(torque_constant=NAN), 'drive_thermal_cycles constant torque_constant must be finite'),
    ('drive_thermal_cycles', dict(damage_curve=np.array([[0, 0], [10, .2], [5, 1]], F)), 'increase strictly'),
    ('drive_thermal_cycles', dict(damage_curve=np.array([[1, 0], [10, .2]], F)), 'inputs must start at zero'),
    ('drive_thermal_cycles', dict(current_curve=np.array([[0, 1.5], [1, 0]], F)), 'nonincreasing in'),
    ('drive_thermal_cycles', dict(current_curve=np.array([0, 1], F)), r'shape \(k, 2\)'),
    ('current_feedback_range', dict(torque_constant=NAN), 'current_feedback_range constant torque_constant'),
    ('current_feedback_range', dict(resistance=F(0)), 'constant resistance must be finite and positive'),
    ('current_feedback_range', dict(thresholds=np.array([[2, 1]] * 3, F)), r'thresholds\[:, 0\] must be below'),
    ('current_feedback_range', dict(gain=F(0)), 'constant gain must be finite and positive'),
    ('current_feedback_range', dict(zero=np.array([[13, 40]] * 3)), 'constant zero must be below max_code'),
    ('current_feedback_range', dict(zero=np.zeros((3, 2), int)), 'constant zero must be at least 1'),
    ('current_feedback_range', dict(zero=np.full((3, 2), 13.)), 'constant zero must be an integer'),
    ('current_feedback_range', dict(max_code=np.int64(2 ** 24)), 'constant max_code must be at most'),
    ('pneumatic_drive', dict(piston_area=F(0)), 'pneumatic_drive constant piston_area must be finite and positive'),
    ('pneumatic_drive', dict(supply_pressure=F(-1)), 'constant supply_pressure must be finite and positive'),
    ('pneumatic_drive', dict(ambient=F(0)), 'constant ambient must be finite and positive'),
    ('pneumatic_drive', dict(dead_volume=NAN), 'constant dead_volume must be finite and nonnegative'),
    ('pneumatic_drive', dict(back_pressure=np.ones((2, 3), F)), 'leading environment axis of length 2'),
    ('winding_implicit_thermal', dict(resistance=F(0)), 'winding_implicit_thermal constant resistance'),
    ('winding_implicit_thermal', dict(capacity=F(0)), 'constant capacity must be finite and positive'),
    ('winding_implicit_thermal', dict(inductance=F(-1)), 'constant inductance must be finite and nonnegative'),
    ('winding_implicit_thermal', dict(ambient=NAN), 'constant ambient must be finite'),
    ('winding_implicit_thermal', dict(capacity=np.ones((NENV, 3), F)), 'no environment axis'),
    ('drive_power', dict(group_slots=2), r'drive_power constant group_slots must be a \(groups, slots\) matrix'),
    ('drive_power', dict(group_slots=[0, 1]), r'constant group_slots must be a \(groups, slots\) matrix'),
    ('drive_power', dict(group_slots=np.array([[0, 1], [1, -1]])), 'lists actuator 1 more than once'),
    ('drive_power', dict(group_slots=np.array([[0, 3]])), 'actuator indices below 3'),
    ('drive_power', dict(group_slots=np.array([[0., 1.]])), 'constant group_slots must hold integers'),
    ('drive_power', dict(drive_budget=F(-1)), 'drive_power constant drive_budget must be finite and nonnegative'),
    ('drive_dc_bus', dict(group_slots=3), 'drive_dc_bus constant group_slots'),
    ('drive_dc_bus', dict(open_voltage=F(0)), 'constant open_voltage must be finite and positive'),
    ('drive_dc_bus', dict(drive_efficiency=F(1.5)), r'constant drive_efficiency must lie in \(0, 1\]'),
    ('drive_dc_bus', dict(capacity=np.ones((NENV, 1), F)), 'no environment axis'),
    ('drive_energy_store', dict(capacity=NAN), 'drive_energy_store constant capacity'),
    ('drive_energy_store', dict(charge_efficiency=F(0)), 'constant charge_efficiency must be finite and positive'),
    ('drive_power_priority', dict(weight=F(0)), 'drive_power_priority constant weight must be finite and positive'),
    ('drive_power_priority', dict(priority=np.array([2., 1, 1])), 'constant priority must be an integer'),
    ('drive_source_polarization', dict(voltage_min=F(14)), 'constant voltage_min must be at most voltage_max'),
    ('drive_source_polarization', dict(time_constant=F(0)), 'constant time_constant must be finite and positive'),
    ('regen_diversion', dict(onset=F(120)), 'constant onset must be below cutoff'),
    ('regen_diversion', dict(heat_capacity=F(0)), 'constant heat_capacity must be finite and positive'),
    ('shared_current_limit', dict(lower=F(1)), 'budget of group 0 is below'),
    ('shared_current_limit', dict(weight=F(0)), 'constant weight must be positive'),
    ('shared_current_limit', dict(lower=F(4)), 'constant lower must be at most upper'),
    ('drive_parameter_drift', dict(mixing=.5), 'drive_parameter_drift constant mixing must be None or a'),
    ('drive_parameter_drift', dict(tau=F(0)), 'constant tau must be finite and positive'),
    ('drive_parameter_drift', dict(bounds=np.stack([BASELINE * 0, BASELINE * 2], axis=-1)),
     'positive lower resistance bound'),
    ('drive_parameter_drift', dict(baseline=BASELINE * 3), 'constant baseline must lie within bounds'),
    ('motor_current', dict(resistance=F(0)), 'motor_current constant resistance must be finite and positive'),
    ('motor_current', dict(inductance=F(-1)), 'constant inductance must be finite and nonnegative'),
    ('motor_current', dict(voltage_limit=np.ones((NENV, 3), F)), 'no environment axis'),
    ('motor_power_off', dict(terminal_mode=np.array([0, 2, 1])), 'constant terminal_mode must be at most 1'),
    ('motor_power_off', dict(terminal_mode=np.array([0., 1, 1])), 'constant terminal_mode must be an integer'),
    ('motor_switch_cycle', dict(period=F(0)), 'motor_switch_cycle constant period must be finite and positive'),
    ('motor_switch_cycle', dict(duty=F(1.5)), r'constant duty must lie in \[0, 1\]'),
    ('actuator_current_loop', dict(kp=F(-1)), 'actuator_current_loop constant kp must be finite and nonnegative'),
    ('actuator_flux_feedback', dict(flux_range=np.array([[.5, .1]] * 3, F)), r'flux_range\[:, 0\] must be at most'),
    ('actuator_flux_feedback', dict(flux_range=np.array([[-.1, .5]] * 3, F)), 'constant flux_range must be finite '
                                                                              'and nonnegative'),
    ('drive_current_slew', dict(rise=NAN), 'drive_current_slew constant rise must be finite and nonnegative'),
    ('current_gain_schedule', dict(speed_grid=np.array([0, 4, 1], F)), 'speed_grid must increase strictly'),
    ('current_gain_schedule', dict(speed_grid=np.array([-1, 1, 4], F)), 'speed_grid knots must be nonnegative'),
    ('current_gain_schedule', dict(kp_table=np.ones((2, 2), F)), r'constant kp_table must have shape \(3, 2\)'),
    ('current_gain_schedule', dict(temperature_grid=np.ones((2, 2), F)), 'must be one-dimensional'),
    ('drive_speed_loop', dict(period=np.array([0, 1, 1])), 'drive_speed_loop constant period must be at least 1'),
    ('drive_speed_loop', dict(period=F(2)), 'constant period must be an integer'),
    ('drive_speed_loop', dict(speed_limit=F(0)), 'constant speed_limit must be finite and positive'),
    ('drive_overload_budget', dict(peak_current=F(.1)), 'constant rated_current must be at most peak_current'),
    ('series_elastic_drive', dict(rotor_inertia=F(0)), 'series_elastic_drive constant rotor_inertia'),
    ('series_elastic_drive', dict(motor_range=np.array([[3, -3]] * 3, F)), r'motor_range\[:, 0\] must be at most'),
    ('dual_encoder_elastic', dict(gear=np.array([2, 0, 1], F)), 'constant gear must not be zero'),
    ('dual_encoder_elastic', dict(zero=np.zeros(2, F)), r'constant zero must have shape \(3, 2\)'),
    ('drive_notch_response', dict(center_hz=F(60)), 'center_hz must be below half the sampling rate'),
    ('drive_notch_response', dict(bandwidth_hz=F(0)), 'constant bandwidth_hz must be finite and positive'),
    ('drive_notch_response', dict(center_hz=np.full((2, 3), 8, F)), 'constant center_hz must be a scalar'),
    ('overrunning_drive', dict(direction=np.array([1, 0, 1])), 'constant direction must be [+]1 or -1'),
    ('overrunning_drive', dict(gear=F(0)), 'overrunning_drive constant gear must not be zero'),
    ('drive_clutch_sync', dict(torque_limit=F(-1)), 'drive_clutch_sync constant torque_limit'),
    ('reversible_drive_energy', dict(drive_efficiency=F(0)), 'constant drive_efficiency must be finite and positive'),
    ('reversible_drive_energy', dict(gear=F(0)), 'reversible_drive_energy constant gear must not be zero'),
    ('drive_backlash', dict(forcerange=np.array([[1, 5]] * 3, F)), 'constant forcerange must contain zero'),
    ('drive_presliding', dict(static_friction=F(.1)), 'constant dynamic_friction must be at most static_friction'),
    ('drive_presliding', dict(stribeck_velocity=F(0)), 'constant stribeck_velocity must be finite and positive'),
    ('drive_reversal', dict(gap=F(-1)), 'drive_reversal constant gap must be finite and nonnegative'),
    ('drive_end_cushion', dict(onset=np.array([[.05, -.05]] * 3, F)), r'onset\[:, 0\] must be at most'),
    ('drive_end_cushion', dict(stiffness=np.full(3, 100, F)), r'constant stiffness must have shape \(3, 2\)'),
    ('actuator_parallel_elastic', dict(force_min=F(3)), 'constant force_min must be at most force_max'),
    ('actuator_parallel_elastic', dict(force_min=INF), 'constant force_min must be finite'),
    ('drive_power_efficiency', dict(drive_efficiency=F(0)), 'drive_power_efficiency constant drive_efficiency'),
    ('drive_power_efficiency', dict(regen_efficiency=F(1.5)), r'constant regen_efficiency must lie in \(0, 1\]'),
    ('drive_thermal', dict(onset=F(120)), 'drive_thermal constant onset must be below cutoff'),
    ('drive_thermal', dict(lower=F(1)), 'constants lower and upper must contain zero'),
    ('drive_thermal', dict(capacity=F(0)), 'constant capacity must be finite and positive'),
    ('drive_smooth_allocation', dict(derate=F(2)), r'constant derate must lie in \[0, 1\]'),
    ('drive_smooth_allocation', dict(weight=F(0), change_weight=F(0)), 'must not both be zero'),
    ('drive_smooth_allocation', dict(rounds=-1), 'constant rounds must be None or a nonnegative integer'),
    ('drive_smooth_allocation', dict(rounds=True), 'constant rounds must be None or a nonnegative integer'),
    ('action_slew_profile', dict(max_rate=NAN), 'action_slew_profile constant max_rate must be finite'),
    ('action_slew_profile', dict(max_accel=F(-1)), 'constant max_accel must be finite and nonnegative'),
    ('action_interpolation', dict(mode='cubic'), "action_interpolation constant mode must be 'linear' or 'smooth'"),
    ('control_packet_state', dict(timeout=np.ones(2, F)), 'constant timeout must be a scalar or one value per'),
    ('control_packet_state', dict(timeout=F(-1)), 'constant timeout must be finite and nonnegative'),
    ('control_packet_state', dict(safe_ctrl=NAN), 'constant safe_ctrl must be finite'),
    ('drive_inverse_map', dict(speed=AXIS[:, ::-1]), 'constant speed must increase strictly'),
    ('drive_inverse_map', dict(torque=np.ones((3, 3, 2), F)), r'constant torque must have shape \(3, 3, 3\)'),
    ('drive_inverse_map', dict(rise=F(-1)), 'constant rise must be finite and nonnegative'),
    ('drive_inverse_map', dict(valid=np.ones((3, 2), F)), 'constant valid must be boolean'),
    ('variable_ratio_drive', dict(speed=np.array([[1, 2, 3, 6]] * 3, F)), 'speed knots must start at zero'),
    ('variable_ratio_drive', dict(drive=np.ones((3, 4), F)), 'constant drive must be zero at the last'),
    ('variable_ratio_drive', dict(lower=F(5)), 'constant lower must be at most upper'),
    ('variable_ratio_drive', dict(regen_efficiency=F(0)), 'constant regen_efficiency must be finite and positive'),
    ('drive_flux_curve', dict(current_table=np.array([-4, 1, -1, 4], F)), 'current_table must increase strictly'),
    ('drive_flux_curve', dict(flux_table=np.array([-.08, .05, .08], F)), 'need the same number'),
    ('drive_flux_curve', dict(resistance=F(-1)), 'drive_flux_curve constant resistance'),
    ('drive_flux_curve', dict(torque_constant=NAN), 'constant torque_constant must be finite'),
    ('drive_torque_ripple', dict(pole_pairs=np.array([4, 0, 2])), 'constant pole_pairs must be at least 1'),
    ('drive_torque_ripple', dict(pole_pairs=4), r'constant pole_pairs must have shape \(3,\)'),
    ('drive_torque_ripple', dict(orders=np.array([[1., 6.]] * 3)), 'constant orders must be an integer'),
    ('drive_torque_ripple', dict(cogging_phase=np.zeros((3, 1), F)), r'constant cogging_phase must have shape'),
    ('drive_slew', dict(rise=np.ones((2, 3), F)), 'leading environment axis of length 2'),
]
GOOD['drive_slew'] = dict(rise=F(2), fall=F(5), lower=F(-1), upper=F(1))


def wiring(name):
    return importlib.import_module(f'neuron_sim.actuation.wiring.{name}')


def check(name, constants):
    module = wiring(name)
    module.check(MODEL, constants, **chain.check_arguments(module.check, NENV, np.dtype(np.float32)))


@pytest.mark.parametrize('name', sorted(GOOD))
def test_valid_insert_constants_pass_the_check(name):
    check(name, dict(GOOD[name]))


@pytest.mark.parametrize('name, change, message', BAD,
                         ids=[f'{index}-{name}-{sorted(change)[0]}' for index, (name, change, _) in enumerate(BAD)])
def test_bad_insert_constants_are_refused_naming_the_constant(name, change, message):
    with pytest.raises(OptionsError, match=message):
        check(name, dict(GOOD[name], **change))


def test_every_insert_with_constants_has_a_check():
    """Every insert listed here declares ``check``, so the chain runs it before the state is sized."""
    for name in GOOD:
        assert callable(getattr(wiring(name), 'check', None)), name


def test_constant_env_axis_rules():
    shape = (3,)
    assert chain.constant('x', 'k', np.ones((4, 3)), shape).shape == (4, 3)
    assert chain.constant('x', 'k', np.ones((4, 3)), shape, env=4).shape == (4, 3)
    assert chain.constant('x', 'k', np.ones((1, 3)), shape, env=4).shape == (1, 3)
    with pytest.raises(OptionsError, match='leading environment axis of length 2, but the Sim has 4'):
        chain.constant('x', 'k', np.ones((2, 3)), shape, env=4)
    with pytest.raises(OptionsError, match='no environment axis'):
        chain.constant('x', 'k', np.ones((4, 3)), shape, env=False)
    with pytest.raises(OptionsError, match='finite and positive'):
        chain.constant('x', 'k', 1e-46, shape, positive=True)


def test_group_slots_rules():
    assert chain.group_slots('x', [[0, 2], [1, -1]], 3).shape == (2, 2)
    for value, message in ((2, 'matrix'), ([0, 1], 'matrix'), ([[0.5]], 'integers'), ([[0, -2]], 'below 3'),
                           ([[0, 0]], 'more than once')):
        with pytest.raises(OptionsError, match=message):
            chain.group_slots('x', value, 3)


def test_bad_current_limit_fails_at_attach_not_as_silent_nan_force():
    constants = dict(GOOD['drive_thermal_cycles'], current_limit=NAN)
    with pytest.raises(OptionsError, match='drive_thermal_cycles constant current_limit'):
        case(actuation.Options(inserts=(ops.Use('drive_thermal_cycles', **constants),)))


def test_scalar_group_slots_fail_at_attach_with_a_named_error():
    """A scalar used to raise a bare TypeError from sizing the state; the check runs first and names it."""
    constants = dict(GOOD['drive_power'], group_slots=2)
    with pytest.raises(OptionsError, match='drive_power constant group_slots'):
        case(actuation.Options(inserts=(ops.Use('drive_power', **constants),)))


def test_scalar_mixing_fails_at_attach_with_a_named_error():
    constants = dict(GOOD['drive_parameter_drift'], mixing=.5)
    with pytest.raises(OptionsError, match='drive_parameter_drift constant mixing'):
        case(actuation.Options(inserts=(ops.Use('drive_parameter_drift', **constants),)))


def test_per_environment_constant_of_the_wrong_length_fails_at_attach():
    constants = dict(GOOD['drive_slew'], rise=np.full((NENV + 1, 3), 2, F))
    with pytest.raises(OptionsError, match=f'leading environment axis of length {NENV + 1}'):
        case(actuation.Options(inserts=(ops.Use('drive_slew', **constants),)))


def test_unknown_interpolation_mode_fails_at_attach():
    with pytest.raises(OptionsError, match="mode must be 'linear' or 'smooth'"):
        case(actuation.Options(inserts=(ops.Use('action_interpolation', mode='cubic'),)))
