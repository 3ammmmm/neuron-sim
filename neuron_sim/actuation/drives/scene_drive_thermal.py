"""Pack explicit scene records for the standalone drive_thermal reference."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scene_drive_thermal",
    summary="Packs per-actuator thermal drive records into unit-converted drive_thermal input tables.",
    reference=(),
    kernel=(),
    static=(),
    host=("DriveThermal", "ThermalInputs", "DriveThermalTable", "load_drive_thermal"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class DriveThermal:
    """One actuator. Units default to those of drive_thermal; power units also apply to loss_coeff.

    lower/upper use torque_unit, capacity uses energy_unit/K, conductance
    uses power_unit/K and loss_coeff uses power_unit/torque_unit**2.
    temperature_unit applies to ambient, onset, cutoff and temperature.
    temperature and valid may be scalars or vectors in environment order.
    """

    lower: float
    upper: float
    ambient: float
    capacity: float
    conductance: float
    loss_coeff: float
    onset: float
    cutoff: float
    temperature: float | Sequence[float]
    enabled: bool = True
    valid: bool | Sequence[bool] = True
    temperature_unit: str = 'C'
    torque_unit: str = 'Nm'
    energy_unit: str = 'J'
    power_unit: str = 'W'


class ThermalInputs(NamedTuple):
    lower: np.ndarray
    upper: np.ndarray
    ambient: np.ndarray
    capacity: np.ndarray
    conductance: np.ndarray
    loss_coeff: np.ndarray
    onset: np.ndarray
    cutoff: np.ndarray
    temperature: np.ndarray
    enabled: np.ndarray


class DriveThermalTable(NamedTuple):
    actuator_names: tuple[str, ...]
    inputs: ThermalInputs


def _numeric(value, shape, field):
    array = np.asarray(value)
    if array.shape not in ((), shape) or array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ValueError(f'expected finite numeric {field}, scalar or shape {shape}')
    return array.astype(np.float64)


def load_drive_thermal(actuator_names: Sequence[str], records: Mapping[str, DriveThermal],
                       nenv: int, *, dtype=np.float32) -> DriveThermalTable:
    """Keep actuator axis order, including unconfigured (disabled, 0 °C) slots.

    Units per record: C/K, Nm/mNm, J/kJ, W/mW. Static vectors are (nu,);
    temperature and enabled are (nenv, nu). Pass **table.inputs._asdict()
    to drive_thermal.run alongside candidate_force and dt. Selection and
    reset are step inputs, not part of the initial state.
    """
    if isinstance(actuator_names, str):
        raise ValueError('expected a sequence of actuator names')
    names = tuple(actuator_names)
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError('expected unique nonempty actuator names')
    if not isinstance(records, Mapping) or not records.keys() <= set(names):
        raise ValueError('expected records keyed by known actuator names')
    if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)) or nenv <= 0:
        raise ValueError('expected positive integer nenv')
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64')

    shape = (nenv, len(names))
    params = np.zeros((8, len(names)), dtype=dtype)
    lower, upper, ambient, capacity, conductance, loss_coeff, onset, cutoff = params
    capacity.fill(1)
    cutoff.fill(1)
    temperature = np.zeros(shape, dtype=dtype)
    enabled = np.zeros(shape, dtype=bool)
    for column, name in enumerate(names):
        if name not in records:
            continue
        record = records[name]
        if not isinstance(record, DriveThermal):
            raise ValueError(f'{name}: expected DriveThermal')
        valid = np.asarray(record.valid)
        if (valid.dtype != np.bool_ or valid.shape not in ((), (nenv,))
                or not isinstance(record.enabled, (bool, np.bool_))):
            raise ValueError(f'{name}: expected boolean enabled and scalar or (nenv,) boolean valid')
        enabled[:, column] = record.enabled & valid
        try:
            offset = {'C': 0, 'K': 273.15}[record.temperature_unit]
            torque = {'Nm': 1, 'mNm': 0.001}[record.torque_unit]
            energy = {'J': 1, 'kJ': 1000}[record.energy_unit]
            power = {'W': 1, 'mW': 0.001}[record.power_unit]
        except KeyError as error:
            raise ValueError(f'{name}: unsupported unit {error}') from error
        with np.errstate(over='ignore'):
            lower[column] = _numeric(record.lower, (), 'lower') * torque
            upper[column] = _numeric(record.upper, (), 'upper') * torque
            ambient[column] = _numeric(record.ambient, (), 'ambient') - offset
            capacity[column] = _numeric(record.capacity, (), 'capacity') * energy
            conductance[column] = _numeric(record.conductance, (), 'conductance') * power
            loss_coeff[column] = _numeric(record.loss_coeff, (), 'loss_coeff') * power / torque**2
            onset[column] = _numeric(record.onset, (), 'onset') - offset
            cutoff[column] = _numeric(record.cutoff, (), 'cutoff') - offset
            temperature[:, column] = _numeric(record.temperature, (nenv,), 'temperature') - offset

    if not np.isfinite(params).all() or not np.isfinite(temperature).all():
        raise ValueError('nonfinite thermal inputs after conversion')
    if np.any((lower > 0) | (upper < 0) | (onset >= cutoff)):
        raise ValueError('torque range must contain zero and onset must precede cutoff')
    if np.any((capacity <= 0) | (conductance < 0) | (loss_coeff < 0)):
        raise ValueError('expected positive capacity and nonnegative conductance and loss coefficient')
    return DriveThermalTable(names, ThermalInputs(*params, temperature, enabled))
