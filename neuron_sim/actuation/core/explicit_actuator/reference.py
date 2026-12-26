"""Batched reference in the supplied Data precision."""

import numpy as np

from neuron_sim.actuation.core.explicit_actuator.static import BINDING as BINDING
from neuron_sim.actuation.core.explicit_actuator.static import MLP, Motor, ports


def run(model, data):
    control = data.ctrl.copy()
    pending = data.explicit_history.copy()
    for port in ports(model):
        command = data.ctrl[:, port.control]
        delay = port.channel.delay
        if delay:
            start = port.start
            pending[:, start:start + delay - 1] = data.explicit_history[:, start + 1:start + delay]
            pending[:, start + delay - 1] = command
            command = data.explicit_history[:, start]
        if port.limits:
            command = np.clip(command, *port.limits)
        speed = data.actuator_velocity[:, port.output]
        drive = port.channel.drive
        if isinstance(drive, Motor):
            effort = drive.stall * command - (drive.stall / drive.free_speed) * speed - drive.load
            command = np.clip(effort, -drive.limit, drive.limit)
        elif isinstance(drive, MLP):
            inputs = np.stack((command, data.actuator_length[:, port.output], speed), axis=1)
            products = inputs[:, None, :] * np.asarray(drive.weights, data.dtype)
            hidden = products.sum(axis=2) + np.asarray(drive.bias, data.dtype)
            command = (np.maximum(hidden, 0) * np.asarray(drive.output, data.dtype)).sum(axis=1) + drive.output_bias
        control[:, port.control] = command
    return data.replace(explicit_ctrl=control, explicit_next=pending)
