"""Explicit scalar transmission drives. Channel indices are model actuator ids.

ctrl is a dimensionless command. Delay is in whole steps (0..64); the
oldest-first FIFO starts at zero. step_explicit_actuator.reset clears the
selected environments. Only a completed step advances the raw command FIFO;
limits apply at dequeue, using current length and speed for feedback.
Delay alone retains the original drive.
Motor and MLP replace gain/bias, not gear, force limits or joint projection.
Length and speed are transmission coordinates (rad or m, per second for
speed); effort is conjugate torque or force (N m or N).
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from neuron_sim.runtime.plan import EXTENSION_KEY, StepExtension, declarations
from neuron_sim.types import BiasType, Binding, DynType, GainType

BINDING = Binding('explicit_actuator', ('ctrl', 'actuator_length', 'actuator_velocity', 'explicit_history'),
                  ('explicit_ctrl', 'explicit_next'))
KEY = EXTENSION_KEY
STAGES = ('mj_fwdPosition', 'mj_fwdVelocity')


def _number(value):
    maximum = float(np.finfo(np.float32).max)
    if isinstance(value, bool) or not isinstance(value, Real) or not -maximum <= value <= maximum:
        raise ValueError('expected a finite float32-representable parameter')
    return float(value)


@dataclass(frozen=True)
class Motor:
    """Motor effort law clip(stall * (ctrl - speed/free_speed) - load, ±limit); load is signed effort.

    Parameters
    ----------
    stall : float
        Effort at unit command and zero speed (N m or N); positive.
    free_speed : float
        Speed at which a unit command gives zero effort; positive.
    limit : float
        Magnitude limit of the effort; positive.
    load : float, optional
        Signed effort subtracted before the limit (default 0).

    Raises
    ------
    ValueError
        A value is not a finite float32 number, or stall, free_speed or limit is not positive and normal.
    """

    stall: float
    free_speed: float
    limit: float
    load: float = 0.

    def __post_init__(self):
        for name in ('stall', 'free_speed', 'limit', 'load'):
            value = _number(getattr(self, name))
            if name != 'load' and value < np.finfo(np.float32).tiny:
                raise ValueError(f'{name} must be positive and normal')
            object.__setattr__(self, name, value)
        _number(self.stall / self.free_speed)


@dataclass(frozen=True)
class MLP:
    """Small network effort law output @ ReLU(weights @ [ctrl, length, speed] + bias) + output_bias.

    Parameters
    ----------
    weights : sequence of sequence of float
        ``(H, 3)`` hidden-layer weights, 1 to 32 hidden units.
    bias : sequence of float
        ``(H,)`` hidden-layer biases.
    output : sequence of float
        ``(H,)`` output weights.
    output_bias : float
        Scalar output bias.

    Raises
    ------
    ValueError
        A value is not a finite float32 number, or the shapes do not match.
    """

    weights: tuple
    bias: tuple
    output: tuple
    output_bias: float

    def __post_init__(self):
        try:
            rows = tuple(tuple(map(_number, row)) for row in self.weights)
            bias = tuple(map(_number, self.bias))
            output = tuple(map(_number, self.output))
        except TypeError as error:
            raise ValueError('invalid MLP arrays') from error
        if (not 1 <= len(rows) <= 32 or any(len(row) != 3 for row in rows)
                or len(rows) != len(bias) or len(rows) != len(output)):
            raise ValueError('expected [H,3], [H], [H] with 1..32 hidden units')
        object.__setattr__(self, 'weights', rows)
        object.__setattr__(self, 'bias', bias)
        object.__setattr__(self, 'output', output)
        object.__setattr__(self, 'output_bias', _number(self.output_bias))


@dataclass(frozen=True)
class Channel:
    """One explicit scalar drive on a model actuator, with an optional command delay line.

    Parameters
    ----------
    actuator : int
        Model actuator id; nonnegative.
    drive : Motor or MLP, optional
        Effort law that replaces the actuator's gain and bias; None (default) keeps the actuator's own
        force law and only delays its command.
    delay : int, optional
        Command delay in whole steps, 0 to 64 (default 0).

    Raises
    ------
    ValueError
        ``actuator`` or ``delay`` is not an integer or is out of range, or ``drive`` is not a Motor, MLP
        or None.
    """

    actuator: int
    drive: Motor | MLP | None = None
    delay: int = 0

    def __post_init__(self):
        for value in (self.actuator, self.delay):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError('actuator and delay must be integers')
        if self.actuator < 0 or not 0 <= self.delay <= 64 or not isinstance(self.drive, Motor | MLP | None):
            raise ValueError('invalid actuator, delay or drive')
        object.__setattr__(self, 'actuator', int(self.actuator))
        object.__setattr__(self, 'delay', int(self.delay))


@dataclass(frozen=True)
class Port:
    control: int
    output: int
    start: int
    channel: Channel
    limits: tuple | None


@dataclass(frozen=True, kw_only=True)
class DriveExtension(StepExtension):
    ports: tuple[Port, ...]


def ports(model):
    """Resolve the program even when the kernel comparison harness binds it to a fresh model."""
    drive = next((item for item in declarations(model) if isinstance(item, DriveExtension)), None)
    if drive is None or not drive.ports:
        raise ValueError('missing explicit drive configuration')
    for port in drive.ports:
        index = port.channel.actuator
        if (index >= model.nactuator or model.actuator_ctrladr[index] != port.control
                or model.actuator_outadr[index] != port.output):
            raise ValueError('incompatible drive port')
        if port.channel.drive is not None and (
                model.actuator_dyntype[index] != DynType.NONE or model.actuator_ctrllimited[index]
                or model.actuator_gaintype[index] != GainType.FIXED or model.actuator_gainprm[index, 0] != 1
                or model.actuator_biastype[index] != BiasType.NONE):
            raise ValueError('explicit effort requires a unit transmission')
    return drive.ports


def sizes(model, program=None):
    depth = max(1, sum(port.channel.delay for port in (ports(model) if program is None else program)))
    return model.nu, model.nout, model.nout, depth, model.nu, depth
