"""Multirotor drones: a quadratic rotor law, a drone model specification and a handle for rotor commands.

A rotor turning at ``w`` rad/s pushes along its site's +z axis with the thrust ``kf * w**2`` newtons and
twists the body about that axis with the drag torque ``-spin * km * w**2`` newton metres, where ``spin`` is
+1 for a rotor that turns counter-clockwise seen from above. In the model each rotor is a site actuator
whose control is the rotor thrust: ``gear = (0, 0, 1, 0, 0, -spin * km / kf)``, fixed gain 1, no bias. The
existing actuation step applies it on every device; nothing here runs during a step.

    import neuron_sim as ns

    sim = ns.Sim(ns.robotics.drone_spec(), nenv=8, device="cpu")
    drone = ns.robotics.Drone(sim.entity("base"))
    drone.set_rotor_speeds([drone.hover_speed()] * 4)
    sim.step(100)
    drone.get_pos()                      # (8, 3), delegated to the entity

The shipped model is ``ns.asset("drone")``: a 27 g quadrotor in X configuration with the rotor sites
``rotor0`` .. ``rotor3`` (front right, back right, back left, front left; spins +1, -1, +1, -1).
"""

import dataclasses
import math

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="quadrotor",
    summary="Rotor thrust and drag torque from rotor speeds, written as site actuator controls of a drone.",
    reference=(),
    kernel=(),
    static=(),
    host=("RotorModel", "drone_spec", "Drone"),
    device_entry=None,
    status="reference",
    internal=False,
    pattern="host",
)


@dataclasses.dataclass(frozen=True)
class RotorModel:
    """Quadratic rotor law: thrust = kf * w**2 (N), drag torque = km * w**2 (N m), w in rad/s.

    Parameters
    ----------
    thrust_coefficient : float, optional
        ``kf`` in N s^2 (default 2.88e-8, a 27 g quadrotor).
    torque_coefficient : float, optional
        ``km`` in N m s^2 (default 7.24e-10).
    max_speed : float, optional
        Highest rotor speed in rad/s (default 2500); commands above it are clipped.
    sites : sequence of str, optional
        Names of the rotor sites, one per rotor (default ``rotor0`` .. ``rotor3``). Each site's +z axis is
        the rotor axis.
    spin : sequence of int, optional
        +1 for a rotor that turns counter-clockwise seen from above (its drag torque on the body points to
        -z), -1 for clockwise; one per site (default ``(1, -1, 1, -1)``).
    motor_time_constant : float, optional
        Time constant in seconds of a first-order lag between the commanded and the applied thrust
        (actuator dynamics ``filterexact``). ``None`` (the default) applies the command at once.

    Raises
    ------
    InvalidArgumentError
        A coefficient or the speed limit is not positive and finite, ``spin`` and ``sites`` differ in
        length, a spin is not +1 or -1, a site name is empty or repeated, or the time constant is not
        positive and finite.
    InvalidTypeError
        A value has the wrong type.
    """

    thrust_coefficient: float = 2.88e-8
    torque_coefficient: float = 7.24e-10
    max_speed: float = 2500.0
    sites: tuple = ("rotor0", "rotor1", "rotor2", "rotor3")
    spin: tuple = (1, -1, 1, -1)
    motor_time_constant: float | None = None

    def __post_init__(self):
        from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

        for field in ("thrust_coefficient", "torque_coefficient", "max_speed"):
            object.__setattr__(self, field, _positive(getattr(self, field), field))
        sites = (self.sites,) if isinstance(self.sites, str) else self.sites
        try:
            sites = tuple(sites)
        except TypeError:
            raise InvalidTypeError(f"sites must be a sequence of site names, got {self.sites!r}") from None
        if not sites:
            raise InvalidArgumentError("sites must name at least one rotor site")
        for site in sites:
            if not isinstance(site, str) or not site:
                raise InvalidArgumentError(f"every rotor site name must be a non-empty string, got {site!r}")
        if len(set(sites)) != len(sites):
            raise InvalidArgumentError(f"rotor site names must be distinct, got {sites}")
        try:
            spin = tuple(self.spin)
        except TypeError:
            raise InvalidTypeError(f"spin must be a sequence of +1 and -1, got {self.spin!r}") from None
        if len(spin) != len(sites):
            raise InvalidArgumentError(f"spin has {len(spin)} entries but there are {len(sites)} rotor sites")
        for value in spin:
            if isinstance(value, (bool, np.bool_)) or value not in (1, -1):
                raise InvalidArgumentError(f"every spin must be +1 or -1, got {value!r}")
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "spin", tuple(int(value) for value in spin))
        if self.motor_time_constant is not None:
            object.__setattr__(self, "motor_time_constant",
                               _positive(self.motor_time_constant, "motor_time_constant"))

    @property
    def n_rotors(self) -> int:
        """Number of rotors: the length of ``sites``."""
        return len(self.sites)

    @property
    def max_thrust(self) -> float:
        """Thrust of one rotor at ``max_speed``: ``kf * max_speed**2`` newtons."""
        return self.thrust_coefficient * self.max_speed ** 2

    def thrust(self, speed):
        """Return the thrust of each rotor, ``kf * w**2`` newtons.

        Parameters
        ----------
        speed : array-like
            Rotor speeds in rad/s, any shape; clipped to ``[0, max_speed]``.

        Returns
        -------
        numpy.ndarray
            float64, the shape of ``speed``.

        Raises
        ------
        InvalidArgumentError
            A speed is not finite.
        """
        w = np.clip(_finite(speed, "speed"), 0.0, self.max_speed)
        return self.thrust_coefficient * w ** 2

    def torque(self, speed):
        """Return the signed drag torque of each rotor about its site's z axis, ``-spin * km * w**2``.

        Parameters
        ----------
        speed : array-like
            Rotor speeds in rad/s, ``(..., n_rotors)`` or a scalar for every rotor; clipped to
            ``[0, max_speed]``.

        Returns
        -------
        numpy.ndarray
            float64, ``(..., n_rotors)``, in newton metres. A rotor with spin +1 gives a negative value.

        Raises
        ------
        InvalidArgumentError
            A speed is not finite.
        ShapeError
            The last axis of ``speed`` is not ``n_rotors`` long.
        """
        w = np.clip(_finite(speed, "speed"), 0.0, self.max_speed)
        if w.ndim > 0 and w.shape[-1] != self.n_rotors:
            from neuron_sim.errors import ShapeError

            raise ShapeError(f"speed must be a scalar or have shape (..., {self.n_rotors}), got {w.shape}")
        spin = np.asarray(self.spin, dtype=np.float64)
        return -spin * self.torque_coefficient * w ** 2

    def speed_for_thrust(self, thrust):
        """Return the rotor speed that gives a thrust, ``sqrt(T / kf)`` rad/s.

        Parameters
        ----------
        thrust : array-like
            Thrust in newtons, any shape; clipped to ``[0, max_thrust]``.

        Returns
        -------
        numpy.ndarray
            float64, the shape of ``thrust``.

        Raises
        ------
        InvalidArgumentError
            A thrust is not finite.
        """
        value = np.clip(_finite(thrust, "thrust"), 0.0, self.max_thrust)
        return np.sqrt(value / self.thrust_coefficient)


def drone_spec(rotor=None, *, file=None):
    """Return a model specification of a drone whose rotors follow ``rotor``.

    The file is loaded, every actuator on a rotor site is removed, and one site actuator per rotor is
    added, named like its site (a sensor or custom tuple entry of the file that named a removed actuator
    names the new one), with
    ``gear = (0, 0, 1, 0, 0, -spin * km / kf)``, fixed gain 1, no bias and
    the control range ``[0, max_thrust]``: its control is the rotor thrust in newtons. With a motor time
    constant the actuator gets ``filterexact`` dynamics with that time constant, so the applied thrust lags
    the command.

    Parameters
    ----------
    rotor : RotorModel, optional
        Rotor constants and site names; default ``RotorModel()``.
    file : str, path-like or mujoco.MjSpec, optional
        A drone that has the rotor sites, in any form ``Scene.add_robot`` takes: an MJCF or URDF path, MJCF
        text (a string starting with ``<``), a shipped model name (see ``ns.assets.names()``) or a
        specification (copied). Default the shipped model ``"drone"`` (``ns.asset("drone")``). Relative mesh,
        height field and texture file names of a file are made absolute, so the specification can be
        compiled or attached anywhere.

    Returns
    -------
    mujoco.MjSpec
        A specification nothing else holds; ``spec.compile()`` or ``ns.Sim(spec)`` builds it, and
        ``Scene.add_robot(spec)`` adds it to a scene.

    Raises
    ------
    SceneError
        No such file or shipped model, the source cannot be parsed, a rotor site is missing, an actuator
        that is not on a rotor site already has a rotor site's name, or a sensor or custom tuple names one of
        several file actuators on one rotor site.
    InvalidTypeError
        ``rotor`` is not a RotorModel, or ``file`` is of another type.
    """
    from neuron_sim.errors import InvalidTypeError, SceneError
    from neuron_sim.runtime import loader

    mujoco = loader.mujoco
    if rotor is None:
        rotor = RotorModel()
    elif not isinstance(rotor, RotorModel):
        raise InvalidTypeError(f"rotor must be a RotorModel, got {type(rotor).__name__}")
    spec = _load(file)

    available = [str(site.name) for site in spec.sites if site.name]
    for site in rotor.sites:
        if site not in available:
            from neuron_sim.errors import unknown

            raise SceneError("the drone model has no rotor site: " + unknown("site", site, available))

    on_site = mujoco.mjtTrn.mjTRN_SITE
    from neuron_sim.scene import _retarget_actuator_sensors, _take_tuples

    deleted = {}                              # name of a removed file actuator -> its rotor site
    tuples = _take_tuples(spec)               # MuJoCo would delete a tuple that names a removed actuator
    for actuator in list(spec.actuators):
        if actuator.trntype == on_site and str(actuator.target) in rotor.sites:
            if actuator.name:
                deleted[str(actuator.name)] = str(actuator.target)
            spec.delete(actuator)
    for actuator in spec.actuators:
        if str(actuator.name) in rotor.sites:
            raise SceneError(f"actuator {str(actuator.name)!r} is not on rotor site {str(actuator.name)!r} but "
                             "has its name; rename it or remove it from the file")

    limited, unlimited = mujoco.mjtLimited.mjLIMITED_TRUE, mujoco.mjtLimited.mjLIMITED_FALSE
    ratio = rotor.torque_coefficient / rotor.thrust_coefficient
    for site, spin in zip(rotor.sites, rotor.spin, strict=True):
        actuator = spec.add_actuator(name=site, trntype=on_site, target=site)
        # Defaults of the file's main class may have set these; rotor actuators start from plain values.
        actuator.gear = [0.0, 0.0, 1.0, 0.0, 0.0, -spin * ratio]
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.gainprm = _parameters(actuator.gainprm, 1.0)
        actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
        actuator.biasprm = _parameters(actuator.biasprm)
        actuator.ctrllimited = limited
        actuator.ctrlrange = [0.0, rotor.max_thrust]
        actuator.forcelimited = unlimited
        if rotor.motor_time_constant is None:
            actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
            actuator.dynprm = _parameters(actuator.dynprm, 1.0)
        else:
            actuator.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
            actuator.dynprm = _parameters(actuator.dynprm, rotor.motor_time_constant)
    # Sensors and tuples of the file that name a removed actuator now name the new actuator on the same site.
    _retarget_actuator_sensors(spec, deleted, {site: site for site in rotor.sites}, tuples)
    return spec


class Drone:
    """A handle on a multirotor entity: rotor commands per environment, everything else from the entity.

    Rotor commands are written to the controls of the rotor actuators (one site actuator per rotor site,
    named like the site, as :func:`drone_spec` makes them); the existing actuation step turns them into
    thrust and drag torque. Any other attribute is the entity's: ``drone.get_pos()``, ``drone.get_quat()``,
    ``drone.get_vel()``, ``drone.set_pos(...)``, ...

    ``Scene.add_drone`` returns a Drone; ``scene.entity(name)`` and ``sim.entity(name)`` return the plain
    entity. For a drone loaded without a scene, ``Drone(sim.entity("base"))`` makes one (the entity of a
    plain simulation is named after its top-level body).

    Parameters
    ----------
    entity : Entity
        The drone's entity. It may be unbound (from ``Scene.add_drone`` before ``build``); every method
        that reads or writes the simulation then raises ``NotBuiltError``.
    rotor : RotorModel, optional
        The rotor constants the model was built with; default ``RotorModel()``.

    Raises
    ------
    InvalidTypeError
        ``entity`` is not an Entity or ``rotor`` is not a RotorModel.
    """

    def __init__(self, entity, rotor=None):
        from neuron_sim.entity import Entity
        from neuron_sim.errors import InvalidTypeError

        if not isinstance(entity, Entity):
            raise InvalidTypeError(f"entity must be an Entity, got {type(entity).__name__}")
        if rotor is None:
            rotor = RotorModel()
        elif not isinstance(rotor, RotorModel):
            raise InvalidTypeError(f"rotor must be a RotorModel, got {type(rotor).__name__}")
        self._entity = entity
        self._rotor = rotor
        self._columns = None
        self._columns_sim = None

    @property
    def entity(self):
        """The drone's entity."""
        return self._entity

    @property
    def rotor(self):
        """The rotor constants (a RotorModel)."""
        return self._rotor

    @property
    def n_rotors(self) -> int:
        """Number of rotors."""
        return len(self._rotor.sites)

    def set_rotor_speeds(self, speed, env_ids=None):
        """Command rotor speeds: the control of each rotor actuator becomes ``kf * w**2``.

        Parameters
        ----------
        speed : array-like
            Rotor speeds in rad/s, ``(n, n_rotors)`` or ``(n_rotors,)`` in the order of ``rotor.sites``;
            clipped to ``[0, max_speed]``.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        NotBuiltError
            The entity is not bound yet.
        ControlError
            A rotor site has no actuator.
        InvalidArgumentError
            A speed is not finite.
        ShapeError
            ``speed`` does not broadcast to ``(n, n_rotors)``.
        """
        self._write(self._rotor.thrust(speed), env_ids)

    def set_thrusts(self, thrust, env_ids=None):
        """Command rotor thrusts in newtons.

        Parameters
        ----------
        thrust : array-like
            ``(n, n_rotors)`` or ``(n_rotors,)`` in the order of ``rotor.sites``; clipped to
            ``[0, max_thrust]``.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        NotBuiltError
            The entity is not bound yet.
        ControlError
            A rotor site has no actuator.
        InvalidArgumentError
            A thrust is not finite.
        ShapeError
            ``thrust`` does not broadcast to ``(n, n_rotors)``.
        """
        self._write(np.clip(_finite(thrust, "thrust"), 0.0, self._rotor.max_thrust), env_ids)

    def get_rotor_speeds(self, env_ids=None):
        """Return the commanded rotor speeds, ``sqrt(ctrl / kf)``.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            float64, ``(n, n_rotors)`` in rad/s. With a motor time constant the applied thrust lags these
            commands.

        Raises
        ------
        NotBuiltError
            The entity is not bound yet.
        ControlError
            A rotor site has no actuator.
        """
        sim = self._entity.sim
        columns = self._ctrl_columns(sim)
        ctrl = np.asarray(sim.read("ctrl", env_ids=env_ids)["ctrl"], dtype=np.float64)[:, columns]
        return np.sqrt(np.clip(ctrl, 0.0, None) / self._rotor.thrust_coefficient)

    def rotor_wrench(self, speed):
        """Return the thrust and the drag torque of each rotor at the given speeds (host arithmetic).

        Parameters
        ----------
        speed : array-like
            Rotor speeds in rad/s, ``(..., n_rotors)``; clipped to ``[0, max_speed]``.

        Returns
        -------
        thrust : numpy.ndarray
            ``(..., n_rotors)`` newtons along each rotor axis.
        torque : numpy.ndarray
            ``(..., n_rotors)`` newton metres about each rotor axis (``RotorModel.torque``).
        """
        torque = self._rotor.torque(speed)
        return np.broadcast_to(self._rotor.thrust(speed), torque.shape).copy(), torque

    def hover_speed(self, env_ids=None):
        """Return the rotor speed at which equal rotors carry the drone's weight, ``sqrt(m g / (n kf))``.

        ``m`` is the total mass of the entity's bodies as the step uses it and ``g`` the magnitude of the
        model's gravity. The value assumes rotor axes parallel to gravity, as when the drone is level.

        With per-environment body records (``ns.randomize.Options(mass=...)``, ``ns.randomize.payload`` or
        ``ns.randomize.mass``, ``ns.rigid.Options(body_override=True)``), ``m`` is the record mass of each
        environment, read from the Sim on every device; otherwise it is the model's ``body_mass``. When the
        masses differ between environments, pass ``env_ids`` to get one speed per environment::

            ids = np.arange(sim.nenv)
            hover = drone.hover_speed(env_ids=ids)
            drone.set_rotor_speeds(np.repeat(hover[:, None], drone.n_rotors, axis=1), env_ids=ids)

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read. None (default) returns a single float, the same for every environment.

        Returns
        -------
        float or numpy.ndarray
            A float in rad/s when ``env_ids`` is None; float64 ``(len(env_ids),)`` otherwise. On a simulation
            with no environments and ``env_ids`` None, the speed for the model mass.

        Raises
        ------
        NotBuiltError
            The entity is not bound yet.
        InvalidArgumentError
            ``env_ids`` is None and the drone's mass differs between environments.
        """
        sim = self._entity.sim
        model = sim._model
        mass = self._masses(sim, env_ids)
        gravity = float(np.linalg.norm(np.asarray(model.opt.gravity, dtype=np.float64)))
        speed = np.sqrt(mass * gravity / (self.n_rotors * self._rotor.thrust_coefficient))
        if env_ids is not None:
            return speed
        if np.ndim(speed) == 0:
            return float(speed)
        if speed.size == 0:
            # No environments: there is no record row to read, so the model mass gives the speed.
            model_mass = float(np.asarray(model.body_mass, dtype=np.float64)[self._entity._bodies].sum())
            return float(np.sqrt(model_mass * gravity / (self.n_rotors * self._rotor.thrust_coefficient)))
        if np.any(speed != speed[0]):
            from neuron_sim.errors import InvalidArgumentError

            raise InvalidArgumentError(
                f"Drone.hover_speed: the mass of {self._entity.name!r} differs between environments (per-environment "
                "body records); pass env_ids for one speed per environment, e.g. "
                "drone.hover_speed(env_ids=np.arange(sim.nenv))")
        return float(speed[0])

    def _masses(self, sim, env_ids):
        """Total mass of the entity's bodies: a float from the model, or ``(n,)`` float64 from the body records.

        With body records declared, the record mass field is read with ``sim.read`` (all rows when ``env_ids``
        is None), which works on every device. Without them it is the model's ``body_mass``, a float, or that
        float repeated for each of ``env_ids``.
        """
        from neuron_sim.rigid.core.body_override_com_pos.static import body_records

        bodies = self._entity._bodies
        found = body_records(sim._model, strict=False)
        if found is None:
            mass = float(np.asarray(sim._model.body_mass, dtype=np.float64)[bodies].sum())
            if env_ids is None:
                return mass
            return np.full(len(sim._env_ids(env_ids)), mass)
        field = found[1][0]
        rows = np.asarray(sim.read(field, env_ids=env_ids)[field], dtype=np.float64)
        return rows[:, bodies].sum(axis=1)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        entity = self.__dict__.get("_entity")
        if entity is None:
            raise AttributeError(name)
        return getattr(entity, name)

    def __dir__(self):
        names = set(super().__dir__())
        entity = self.__dict__.get("_entity")
        if entity is not None:
            names.update(name for name in dir(entity) if not name.startswith("_"))
        return sorted(names)

    def __repr__(self) -> str:
        rotor = self._rotor
        state = "" if self._entity.bound else ", not built"
        return (f"Drone({self._entity.name!r}, rotors={self.n_rotors}, kf={rotor.thrust_coefficient:g}, "
                f"km={rotor.torque_coefficient:g}, max_speed={rotor.max_speed:g}{state})")

    # ------------------------------------------------------------------ private helpers

    def _write(self, values, env_ids):
        """Write ``values`` (``(n, n_rotors)`` or ``(n_rotors,)``) into the rotor controls of ``env_ids``."""
        sim = self._entity.sim
        columns = self._ctrl_columns(sim)
        ids = None if env_ids is None else np.asarray(env_ids)
        rows = np.array(sim.read("ctrl", env_ids=ids)["ctrl"], dtype=sim.dtype, order="C")
        array = np.asarray(values, dtype=sim.dtype)
        try:
            block = np.broadcast_to(array, (rows.shape[0], columns.size))
        except ValueError:
            from neuron_sim.errors import ShapeError

            raise ShapeError(f"rotor commands must have shape ({rows.shape[0]}, {columns.size}) or "
                             f"({columns.size},), got {array.shape}") from None
        rows[:, columns] = block
        sim.write(env_ids=ids, ctrl=rows)

    def _ctrl_columns(self, sim):
        """The ``ctrl`` column of each rotor actuator, in the order of ``rotor.sites``; cached per simulation.

        A rotor's actuator is the entity actuator named like its site (a scene drone) or, when the entity
        lists none, the one site actuator on the entity's site of that name (a drone loaded without a scene,
        whose site actuators carry no entity prefix).
        """
        if self._columns is not None and self._columns_sim is sim:
            return self._columns
        from neuron_sim.errors import ControlError
        from neuron_sim.sim import model_names
        from neuron_sim.types import TrnType

        entity = self._entity
        model = sim._model
        names = list(entity.actuators)
        trntype = np.asarray(model.actuator_trntype)
        trnid = np.asarray(model.actuator_trnid).reshape(-1, 2)
        ctrladr = np.asarray(model.actuator_ctrladr)
        ctrlnum = np.asarray(model.actuator_ctrlnum)
        site_names = model_names(model, "site")
        site_body = np.asarray(model.site_bodyid)
        bodies = {int(body) for body in entity._bodies}
        ids = []
        for site in self._rotor.sites:
            if site in names:
                ids.append(int(entity._actuator_ids[names.index(site)]))
                continue
            wanted = {site, entity.prefix + site}
            found = [a for a in range(trntype.size)
                     if int(trntype[a]) == TrnType.SITE and site_names[int(trnid[a, 0])] in wanted
                     and int(site_body[int(trnid[a, 0])]) in bodies]
            if len(found) != 1:
                listed = ", ".join(repr(name) for name in names) or "none"
                what = "no actuator" if not found else f"{len(found)} site actuators"
                raise ControlError(f"drone {entity.name!r}: rotor site {site!r} has {what}; the entity's "
                                   f"actuators are {listed}. Build the model with drone_spec or Scene.add_drone")
            ids.append(found[0])
        for a, site in zip(ids, self._rotor.sites, strict=True):
            if int(ctrlnum[a]) != 1:
                raise ControlError(f"drone {entity.name!r}: the actuator of rotor site {site!r} takes "
                                   f"{int(ctrlnum[a])} controls; a rotor actuator takes one")
        self._columns = np.asarray([int(ctrladr[a]) for a in ids], dtype=np.intp)
        self._columns_sim = sim
        return self._columns


# ---------------------------------------------------------------------------------------------------------
# Private helpers

def _positive(value, what):
    """``value`` as a float; ``InvalidArgumentError`` unless it is positive and finite."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

    if isinstance(value, (bool, np.bool_)):
        raise InvalidTypeError(f"{what} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InvalidTypeError(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(number) or number <= 0:
        raise InvalidArgumentError(f"{what} must be positive and finite, got {value!r}")
    return number


def _finite(value, what):
    """``value`` as a float64 array; ``InvalidArgumentError`` when an entry is not finite."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError

    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise InvalidTypeError(f"{what} must be numbers, got {value!r}") from None
    if not np.all(np.isfinite(array)):
        raise InvalidArgumentError(f"every {what} must be finite")
    return array


def _parameters(current, first=None):
    """A parameter vector as long as ``current``, all zero except a first entry ``first`` when given."""
    values = [0.0] * len(current)
    if first is not None:
        values[0] = float(first)
    return values


def _load(file):
    """The specification of ``file`` (the shipped drone when ``None``), with absolute asset file names.

    Loads through the scene's loader, so ``file`` takes every source ``Scene.add_robot`` takes.
    """
    from neuron_sim.scene import _absolute_assets, _load_spec

    spec, folder, _ = _load_spec("drone" if file is None else file)
    if folder is not None:
        _absolute_assets(spec, folder)
    return spec
