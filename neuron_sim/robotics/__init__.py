"""Robotics tools: batched inverse kinematics and quadrotor drones.

Inverse kinematics
    ``inverse_kinematics(entity, link, pos, quat)`` finds joint positions that bring one or more links of an
    entity to world-frame targets, in every environment at once, by damped least squares. Kinematics and
    Jacobians run through the engine's own operators (on the simulation's device by default); the small
    linear solves run on the host. ``Entity.inverse_kinematics`` is the same call on a handle. The result is
    an ``IKResult``; ``pose_error`` is the position and rotation error it measures.

    Example::

        import neuron_sim as ns

        scene = ns.Scene()
        arm = scene.add_robot("arm.xml", name="arm", fixed_base=True)
        sim = scene.build(nenv=16)
        result = ns.robotics.inverse_kinematics(arm, "hand", pos=[0.3, 0.1, 0.4], quat=[0, 1, 0, 0])
        print(result.error, result.converged)
        arm.set_qpos(result.qpos)

Drones
    ``RotorModel`` is the quadratic rotor law (thrust and drag torque from rotor speed), ``drone_spec`` makes
    the model specification of a quadrotor with one site actuator per rotor, and ``Drone`` is a handle that
    commands rotor speeds or thrusts per environment. ``Scene.add_drone`` adds the shipped ``drone`` model.

    Example::

        import neuron_sim as ns

        scene = ns.Scene()
        scene.add_plane()
        drone = scene.add_drone(pos=(0, 0, 0.5))
        sim = scene.build(nenv=8)
        drone.set_rotor_speeds([drone.hover_speed()] * drone.n_rotors)
        sim.step(100)
        print(drone.get_pos())

Every name is loaded on first use, so importing ``neuron_sim.robotics`` needs neither MuJoCo nor the kernels.
"""

__all__ = ["IKResult", "pose_error", "inverse_kinematics", "RotorModel", "drone_spec", "Drone"]

_BATCHED_IK = ("IKResult", "pose_error", "inverse_kinematics")
_QUADROTOR = ("RotorModel", "drone_spec", "Drone")


def __getattr__(name):
    if name in _BATCHED_IK:
        from neuron_sim.robotics import batched_ik

        return getattr(batched_ik, name)
    if name in _QUADROTOR:
        from neuron_sim.robotics import quadrotor

        return getattr(quadrotor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
