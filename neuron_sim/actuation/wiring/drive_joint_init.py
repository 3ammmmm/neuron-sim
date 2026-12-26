"""Binds the simulation's actuator moments, joint velocities and timestep to drive_joint_init."""

from neuron_sim import ops


def run(previous, episode, mode, voltage, group, actuator_moment, qvel, opt, device, **parameters):
    """Select the entry drive state of each environment and advance one electrothermal frame.

    The motors are the simulation's actuator outputs. ``parameters`` are the keyword arguments of
    ``drive_joint_init`` (motor and supply parameters, ``point``, ``history``). Returns the
    ``JointInitResult``; nothing is written to the simulation.
    """
    return ops.run('drive_joint_init', previous, episode, mode, actuator_moment, qvel, voltage, group,
                   opt.timestep, device=device, **parameters)
