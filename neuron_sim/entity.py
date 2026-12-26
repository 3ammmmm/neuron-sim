"""Entity handles: one robot or object of a simulation, addressed by name.

An entity is a set of root bodies and every body below them. ``sim.entity(name)`` returns its handle;
``Scene.add_robot`` and the other scene methods return the same kind of handle before the scene is built.
The handle looks up links, joints, degrees of freedom (dofs), sites and actuators by name, reads and writes
the entity's slice of the batch state for every environment or a subset of them, gives the base pose and
velocity in the world frame and named start poses (keyframes), and turns joint targets into actuator
controls.

Names
    Bodies, joints, sites and actuators keep their model names with the entity prefix removed (a scene
    robot named ``"arm"`` is attached with the prefix ``"arm/"``). Every lookup accepts the short or the
    full name. A hinge or slide joint has one dof named like the joint; a ball joint has three dofs named
    ``"<joint>:0"`` to ``"<joint>:2"``; a free joint has six, ``"<joint>:0"`` to ``"<joint>:5"`` (0-2
    linear, 3-5 angular). Unnamed elements are called ``"body<id>"``, ``"joint<id>"``, ``"site<id>"`` and
    ``"actuator<id>"`` with their model id.

Shapes
    Every getter returns a new NumPy array with the environment axis first, ``(n, ...)``, where ``n`` is
    ``len(env_ids)`` or ``sim.nenv``. Every setter accepts array-likes, casts them to the simulation dtype
    and broadcasts a value without the environment axis over the selected environments. A value of the
    wrong shape, or a ragged sequence, raises ``ShapeError``; a value that is not numbers raises
    ``InvalidTypeError``. Both messages name the argument.

Example::

    import neuron_sim as ns

    sim = ns.Sim("cartpole.xml", nenv=8, device="cpu")
    cart = sim.entity("cart")
    cart.set_dofs_position([0.0, 0.1], ["slider", "hinge"])
    cart.control_dofs_force([1.0])
    sim.step()
    print(cart.get_dofs_position())
"""

from __future__ import annotations

import dataclasses
from copy import copy as _copy
from collections.abc import Iterable, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from neuron_sim.sim import model_names
from neuron_sim.types import BiasType, DynType, GainType, JointType, TrnType

if TYPE_CHECKING:
    from neuron_sim.deformables.handles import DeformableEntity
    from neuron_sim.robotics.batched_ik import IKResult
    from neuron_sim.sim import Sim

__all__ = ["Entity", "JointInfo", "lookup"]

_JOINT_TYPE_NAMES = {JointType.FREE: "free", JointType.BALL: "ball", JointType.SLIDE: "slide",
                     JointType.HINGE: "hinge"}
_JOINT_QPOS = {JointType.FREE: 7, JointType.BALL: 4, JointType.SLIDE: 1, JointType.HINGE: 1}
_JOINT_DOFS = {JointType.FREE: 6, JointType.BALL: 3, JointType.SLIDE: 1, JointType.HINGE: 1}
_CONTROL_KINDS = ("position", "velocity", "force")
# Activation dynamics whose steady state equals the control; an integrator turns ctrl into a rate instead.
_STEADY_DYNAMICS = (DynType.NONE, DynType.FILTER, DynType.FILTEREXACT)


@dataclasses.dataclass(frozen=True)
class JointInfo:
    """Description of one joint of an entity.

    ``Entity.joint`` describes a joint of an entity; ``Sim.joint`` describes any joint of the model.

    Attributes
    ----------
    name : str
        The joint name without the entity prefix (``Entity.joint``), or the full model name (``Sim.joint``).
    type : str
        ``"free"``, ``"ball"``, ``"slide"`` or ``"hinge"``.
    qpos : tuple of int
        The columns of ``qpos`` (the whole model's) that hold this joint's coordinates: 7 for a free joint
        (position, then quaternion ``w, x, y, z``), 4 for a ball joint, 1 otherwise.
    dofs : tuple of int
        The entity-local dof indices of this joint (positions in ``Entity.dof_names``); from ``Sim.joint``
        the model dof ids, the same as ``qvel``.
    range : tuple of float or None
        ``(lower, upper)`` when the joint is limited, else ``None``. For a ball joint the upper value is the
        largest rotation angle.
    qvel : tuple of int
        The columns of ``qvel`` (the whole model's, the model dof ids) of this joint: 6 for a free joint
        (linear in the world frame, then angular in the body frame), 3 for a ball joint, 1 otherwise.
    """

    name: str
    type: str
    qpos: tuple[int, ...]
    dofs: tuple[int, ...]
    range: tuple[float, float] | None
    qvel: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class _Drive:
    """How one actuator turns a dof target into its control value: ``ctrl = scale * target + offset``."""

    actuator: int
    column: int
    scale: float
    offset: float


class Entity:
    """Handle on one entity (robot or object) of a simulation.

    A handle made by ``Scene.add_*`` is unbound until ``Scene.build`` binds it; ``sim.entity(name)`` returns
    a bound handle. Only ``name``, ``prefix`` and ``bound`` work on an unbound handle; everything else raises
    ``NotBuiltError``.

    Parameters
    ----------
    name : str
        The entity name, as ``sim.entities()`` lists it.
    roots : sequence of str, optional
        Full model names of the entity's root bodies. Empty means the one body called ``name``.
    prefix : str, optional
        The prefix of the entity's model names (``"arm/"`` for a scene robot called ``"arm"``). Actuators
        whose name starts with it belong to the entity even when they drive no joint of it.

    Notes
    -----
    Joint actuators (joint transmission) whose joint is in the entity belong to it. Actuators are listed in
    model id order. Kinematic values (``xpos``, ``xquat``, ``site_xpos``, ``cvel``, ``subtree_com``) are
    those of the last kinematics pass: the last ``sim.forward()`` or the start of the last ``sim.step()``.
    Call ``sim.forward()`` after writing state to refresh them.
    """

    def __init__(self, name: str, *, roots: Sequence[str] = (), prefix: str = "") -> None:
        if not isinstance(name, str) or not name:
            from neuron_sim.errors import InvalidTypeError

            raise InvalidTypeError(f"entity name must be a non-empty string, got {name!r}")
        if isinstance(roots, str):
            roots = (roots,)
        self.name: str = name
        self.prefix: str = str(prefix)
        self._roots: tuple[str, ...] = tuple(str(root) for root in roots) or (name,)
        self._sim: Sim | None = None

    # ------------------------------------------------------------------ binding

    def _bind(self, sim: Sim) -> None:
        """Compute every index table of this entity from the model of ``sim`` and keep ``sim``.

        Raises
        ------
        UnknownNameError
            A root body is not in the model.
        SceneError
            A root body is the world body.
        """
        from neuron_sim.errors import SceneError, UnknownNameError

        model = sim._model
        body_names = model_names(model, "body")
        roots = []
        for root in self._roots:
            if root not in body_names:
                raise UnknownNameError(_unknown("body", root, [n for n in body_names if n]))
            body = body_names.index(root)
            if body == 0:
                raise SceneError(f"entity {self.name!r}: the world body cannot be an entity root")
            roots.append(body)
        bodies = _subtree(np.asarray(model.body_parentid), roots)
        prefix = self.prefix

        def local(full: str, kind: str, index: int) -> str:
            if not full:
                return f"{kind}{index}"
            return full[len(prefix):] if prefix and full.startswith(prefix) and len(full) > len(prefix) else full

        # links
        self._bodies = np.asarray(bodies, dtype=np.intp)
        self._link_names = tuple(local(body_names[b], "body", b) for b in bodies)
        self._link_index = _index_table(self._link_names, [body_names[b] for b in bodies], bodies)

        # joints and dofs
        body_set = set(bodies)
        jnt_type = np.asarray(model.jnt_type)
        jnt_bodyid = np.asarray(model.jnt_bodyid)
        jnt_qposadr = np.asarray(model.jnt_qposadr)
        jnt_dofadr = np.asarray(model.jnt_dofadr)
        jnt_limited = np.asarray(model.jnt_limited)
        jnt_range = np.asarray(model.jnt_range)
        joint_full = model_names(model, "joint")
        joints = [j for j in range(len(jnt_type)) if int(jnt_bodyid[j]) in body_set]
        joint_names, infos, qpos_cols, dof_cols, dof_names, dof_types, dof_joint = [], [], [], [], [], [], []
        for j in joints:
            kind = JointType(int(jnt_type[j]))
            name = local(joint_full[j], "joint", j)
            qpos = tuple(range(int(jnt_qposadr[j]), int(jnt_qposadr[j]) + _JOINT_QPOS[kind]))
            ndof = _JOINT_DOFS[kind]
            first = len(dof_cols)
            limited = bool(jnt_limited[j]) and kind != JointType.FREE
            infos.append(JointInfo(
                name=name, type=_JOINT_TYPE_NAMES[kind], qpos=qpos, dofs=tuple(range(first, first + ndof)),
                range=(float(jnt_range[j, 0]), float(jnt_range[j, 1])) if limited else None,
                qvel=tuple(range(int(jnt_dofadr[j]), int(jnt_dofadr[j]) + ndof))))
            joint_names.append(name)
            qpos_cols.extend(qpos)
            dof_cols.extend(range(int(jnt_dofadr[j]), int(jnt_dofadr[j]) + ndof))
            dof_names.extend([name] if ndof == 1 else [f"{name}:{k}" for k in range(ndof)])
            dof_types.extend([kind] * ndof)
            dof_joint.extend([len(joint_names) - 1] * ndof)
        self._joint_ids = np.asarray(joints, dtype=np.intp)
        self._joint_names = tuple(joint_names)
        self._joint_infos = tuple(infos)
        self._joint_index = _index_table(self._joint_names, [joint_full[j] for j in joints],
                                         range(len(joints)))
        self._qpos_cols = np.asarray(qpos_cols, dtype=np.intp)
        self._dof_cols = np.asarray(dof_cols, dtype=np.intp)
        self._dof_names = tuple(dof_names)
        self._dof_index = {name: index for index, name in enumerate(dof_names)}
        self._dof_types = tuple(dof_types)
        self._dof_joint = tuple(dof_joint)
        # qpos column of each position-capable (hinge or slide) dof, -1 for ball and free dofs
        self._dof_qpos = np.asarray(
            [infos[dof_joint[d]].qpos[0] if dof_types[d] in (JointType.HINGE, JointType.SLIDE) else -1
             for d in range(len(dof_names))], dtype=np.intp)

        # sites
        try:
            site_body = np.asarray(model.site_bodyid).reshape(-1)
        except AttributeError:
            site_body = np.zeros(0, dtype=np.intp)
        site_full = model_names(model, "site")
        sites = [s for s in range(site_body.size) if int(site_body[s]) in body_set]
        self._site_ids = np.asarray(sites, dtype=np.intp)
        self._site_names = tuple(local(site_full[s] if s < len(site_full) else "", "site", s) for s in sites)
        self._site_index = _index_table(self._site_names,
                                        [site_full[s] if s < len(site_full) else "" for s in sites], sites)

        # keyframes
        self._keyframe_values = _keyframe_values(sim, self.name, joints, self._qpos_cols, self._dof_cols)

        # actuators
        trntype = np.asarray(model.actuator_trntype)
        trnid = np.asarray(model.actuator_trnid).reshape(-1, 2)
        ctrladr = np.asarray(model.actuator_ctrladr)
        ctrlnum = np.asarray(model.actuator_ctrlnum)
        actuator_full = model_names(model, "actuator")
        joint_position = {int(j): index for index, j in enumerate(joints)}
        actuators = []
        for a in range(len(trntype)):
            on_joint = (int(trntype[a]) in (TrnType.JOINT, TrnType.JOINTINPARENT)
                        and int(trnid[a, 0]) in joint_position)
            named = bool(prefix) and actuator_full[a].startswith(prefix)
            if on_joint or named:
                actuators.append(a)
        self._actuator_ids = np.asarray(actuators, dtype=np.intp)
        self._actuator_names = tuple(local(actuator_full[a], "actuator", a) for a in actuators)
        self._ctrl_cols = np.asarray(
            [c for a in actuators for c in range(int(ctrladr[a]), int(ctrladr[a]) + int(ctrlnum[a]))],
            dtype=np.intp)

        # control kinds and drives
        kinds: list[list[str]] = [[] for _ in dof_names]
        drives: dict[str, dict[int, _Drive]] = {kind: {} for kind in _CONTROL_KINDS}
        for a in actuators:
            if int(trntype[a]) not in (TrnType.JOINT, TrnType.JOINTINPARENT):
                continue
            position = joint_position.get(int(trnid[a, 0]))
            if position is None:
                continue
            info = infos[position]
            kind, drive = _classify(model, a, JointType(int(jnt_type[joints[position]])))
            for dof in info.dofs:
                if kind not in kinds[dof]:
                    kinds[dof].append(kind)
            if drive is not None and info.dofs[0] not in drives[kind]:
                drives[kind][info.dofs[0]] = drive
        self._kinds = tuple(tuple(k) for k in kinds)
        self._drives = drives

        # base
        root = roots[0]
        free = [j for j in joints if int(jnt_bodyid[j]) == root and int(jnt_type[j]) == JointType.FREE]
        self._root = root
        self._free = (int(jnt_qposadr[free[0]]), int(jnt_dofadr[free[0]])) if free else None
        self._welded = int(np.asarray(model.body_weldid)[root]) == 0
        self._root_com = int(np.asarray(model.body_rootid)[root])
        self._sim = sim

    def _need(self) -> Sim:
        """The bound simulation; ``NotBuiltError`` when the handle is not bound yet."""
        if self._sim is None:
            from neuron_sim.errors import NotBuiltError

            raise NotBuiltError(f"entity {self.name!r} is not built yet; call scene.build() first")
        return self._sim

    # ------------------------------------------------------------------ metadata

    @property
    def bound(self) -> bool:
        """Whether this handle is bound to a simulation (``True`` after ``Scene.build`` or ``sim.entity``)."""
        return self._sim is not None

    @property
    def sim(self) -> Sim:
        """The simulation this handle reads and writes.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        """
        return self._need()

    @property
    def links(self) -> tuple[str, ...]:
        """Names of the entity's bodies (links) in model id order, without the entity prefix."""
        self._need()
        return self._link_names

    @property
    def joints(self) -> tuple[str, ...]:
        """Names of the entity's joints in model id order, without the entity prefix."""
        self._need()
        return self._joint_names

    @property
    def dof_names(self) -> tuple[str, ...]:
        """Names of the entity's dofs in dof order; ball and free joint dofs are ``"<joint>:<k>"``."""
        self._need()
        return self._dof_names

    @property
    def actuators(self) -> tuple[str, ...]:
        """Names of the entity's actuators in model id order, without the entity prefix."""
        self._need()
        return self._actuator_names

    @property
    def sites(self) -> tuple[str, ...]:
        """Names of the sites on the entity's bodies in model id order, without the entity prefix.

        Unnamed sites are called ``"site<id>"`` with their model id.
        """
        self._need()
        return self._site_names

    @property
    def keyframes(self) -> tuple[str, ...]:
        """Names of the start poses this entity knows, in file order (see :meth:`keyframe`)."""
        self._need()
        return tuple(self._keyframe_values)

    @property
    def n_links(self) -> int:
        """Number of bodies of the entity."""
        return len(self.links)

    @property
    def n_joints(self) -> int:
        """Number of joints of the entity."""
        return len(self.joints)

    @property
    def n_dofs(self) -> int:
        """Number of dofs (velocity coordinates) of the entity; the width of ``get_qvel``."""
        return len(self.dof_names)

    @property
    def n_qpos(self) -> int:
        """Number of position coordinates of the entity; the width of ``get_qpos``."""
        self._need()
        return int(self._qpos_cols.size)

    @property
    def base_link(self) -> str:
        """Name of the base link: the first root body."""
        self._need()
        return self._link_names[int(np.flatnonzero(self._bodies == self._root)[0])]

    @property
    def is_free(self) -> bool:
        """Whether the base link has a free joint (so ``set_pos`` and ``set_quat`` work)."""
        self._need()
        return self._free is not None

    def joint(self, name: str) -> JointInfo:
        """Describe one joint.

        Parameters
        ----------
        name : str
            The joint name, with or without the entity prefix.

        Returns
        -------
        JointInfo
            Its short name, type, global qpos columns, entity-local dofs and range.

        Raises
        ------
        UnknownNameError
            No joint of the entity has that name; the message suggests close names.
        """
        self._need()
        return self._joint_infos[self._find(self._joint_index, name, "joint", self._joint_names)]

    def link(self, name: str) -> int:
        """Return the model body id of one link.

        Parameters
        ----------
        name : str
            The link name, with or without the entity prefix.

        Returns
        -------
        int
            The body id in the whole model (the index of ``xpos`` and the other body fields).

        Raises
        ------
        UnknownNameError
            No link of the entity has that name; the message suggests close names.
        """
        self._need()
        return int(self._find(self._link_index, name, "link", self._link_names))

    def site(self, name: str) -> int:
        """Return the model site id of one site of the entity.

        Parameters
        ----------
        name : str
            The site name, with or without the entity prefix.

        Returns
        -------
        int
            The site id in the whole model (the index of ``site_xpos`` and the other site fields).

        Raises
        ------
        UnknownNameError
            No site of the entity has that name; the message suggests close names.
        """
        self._need()
        return int(self._find(self._site_index, name, "site", self._site_names))

    def keyframe(self, name: str) -> dict[str, np.ndarray]:
        """Return one named start pose of the entity.

        For a robot added with ``Scene.add_robot``: the keyframes of its file, with a free base moved by the
        ``pos`` and ``quat`` it was added with. Otherwise: the named keyframes of the model itself, sliced to
        the entity. Joints a keyframe does not cover (a free joint added by ``fixed_base=False``) take the
        model's ``qpos0`` and zero velocity.

        Parameters
        ----------
        name : str
            One of :attr:`keyframes`: the keyframe name, or ``"key<k>"`` for the unnamed keyframe ``k``.

        Returns
        -------
        dict of str to numpy.ndarray
            ``"qpos"``: a new ``(n_qpos,)`` array in the order of :meth:`get_qpos`; ``"qvel"``: a new
            ``(n_dofs,)`` array in the order of :meth:`get_qvel`; both of the Sim dtype, ready for
            :meth:`set_qpos` and :meth:`set_qvel`.

        Raises
        ------
        UnknownNameError
            The entity has no keyframe of that name; the message lists the keyframes (also a KeyError).

        Examples
        --------
        >>> q = robot.keyframe("standing")
        >>> robot.set_qpos(q["qpos"], zero_velocity=True)
        >>> sim.forward()
        """
        sim = self._need()
        values = self._keyframe_values.get(name) if isinstance(name, str) else None
        if values is None:
            from neuron_sim.errors import UnknownNameError

            raise UnknownNameError(f"entity {self.name!r}: {_unknown('keyframe', name, self._keyframe_values)}")
        qpos, qvel = values
        return {"qpos": np.array(qpos, dtype=sim.dtype), "qvel": np.array(qvel, dtype=sim.dtype)}

    def dofs(self, names: Any = None) -> np.ndarray:
        """Resolve dof selectors to entity-local dof indices.

        Parameters
        ----------
        names : str, int or sequence of them, optional
            Joint names (each expands to all of its dofs), dof names, or entity-local dof indices, with or
            without the entity prefix. ``None`` selects every dof.

        Returns
        -------
        numpy.ndarray
            1-D ``intp`` array of entity-local dof indices, in the order given.

        Raises
        ------
        UnknownNameError
            A name is neither a dof nor a joint of the entity.
        OutOfRangeError
            An index is not in ``range(n_dofs)``.
        InvalidTypeError
            A selector is neither a string nor an integer.
        """
        self._need()
        if names is None:
            return np.arange(len(self._dof_names), dtype=np.intp)
        result: list[int] = []
        for item in _items(names):
            if isinstance(item, str):
                result.extend(self._dof_by_name(item))
            else:
                result.append(self._dof_by_index(item))
        return np.asarray(result, dtype=np.intp)

    # ------------------------------------------------------------------ state

    def get_qpos(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the entity's position coordinates.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, n_qpos)``: the entity's ``qpos`` columns in model order (see ``joint(name).qpos``).
        """
        sim = self._need()
        return sim.read("qpos", env_ids=env_ids)["qpos"][:, self._qpos_cols]

    def set_qpos(self, qpos: Any, env_ids: Sequence[int] | None = None, *, zero_velocity: bool = False) -> None:
        """Write the entity's position coordinates.

        Parameters
        ----------
        qpos : array-like
            ``(n, n_qpos)`` or ``(n_qpos,)``; quaternions are written as given.
        env_ids : sequence of int, optional
            Environments to write; all by default.
        zero_velocity : bool, optional
            Also set the entity's velocities to zero.

        Raises
        ------
        ShapeError
            ``qpos`` does not broadcast to ``(n, n_qpos)``.

        Notes
        -----
        Kinematic fields are not recomputed; call ``sim.forward()`` to refresh them.
        """
        sim = self._need()
        ids = _ids(env_ids)
        fields = ("qpos", "qvel") if zero_velocity else ("qpos",)
        rows = _rows(sim, fields, ids)
        n = rows["qpos"].shape[0]
        rows["qpos"][:, self._qpos_cols] = _values(sim, qpos, n, self._qpos_cols.size, "qpos")
        if zero_velocity:
            rows["qvel"][:, self._dof_cols] = 0
        sim.write(env_ids=ids, **rows)

    def get_qvel(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the entity's velocity coordinates.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, n_dofs)``: the entity's ``qvel`` columns in dof order. A free joint's linear part is in
            the world frame and its angular part in the body frame; a ball joint's is in the body frame.
        """
        sim = self._need()
        return sim.read("qvel", env_ids=env_ids)["qvel"][:, self._dof_cols]

    def set_qvel(self, qvel: Any, env_ids: Sequence[int] | None = None) -> None:
        """Write the entity's velocity coordinates.

        Parameters
        ----------
        qvel : array-like
            ``(n, n_dofs)`` or ``(n_dofs,)``, in the frames ``get_qvel`` describes.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        ShapeError
            ``qvel`` does not broadcast to ``(n, n_dofs)``.
        """
        sim = self._need()
        ids = _ids(env_ids)
        rows = _rows(sim, ("qvel",), ids)
        n = rows["qvel"].shape[0]
        rows["qvel"][:, self._dof_cols] = _values(sim, qvel, n, self._dof_cols.size, "qvel")
        sim.write(env_ids=ids, **rows)

    def get_dofs_position(self, dofs: Any = None, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the positions of hinge and slide dofs.

        Parameters
        ----------
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them. ``None`` selects every hinge and slide dof.
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, k)``: joint angles (radians) or slide positions, read from ``qpos``.

        Raises
        ------
        ControlError
            A selected dof belongs to a ball or free joint; read those with ``get_qpos``.
        """
        sim = self._need()
        columns = self._position_columns(dofs)
        return sim.read("qpos", env_ids=env_ids)["qpos"][:, columns]

    def set_dofs_position(self, position: Any, dofs: Any = None, env_ids: Sequence[int] | None = None, *,
                          zero_velocity: bool = True) -> None:
        """Write the positions of hinge and slide dofs.

        Parameters
        ----------
        position : array-like
            ``(n, k)`` or ``(k,)`` for the ``k`` selected dofs.
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them. ``None`` selects every hinge and slide dof.
        env_ids : sequence of int, optional
            Environments to write; all by default.
        zero_velocity : bool, optional
            Also set the velocities of the selected dofs to zero (default).

        Raises
        ------
        ControlError
            A selected dof belongs to a ball or free joint; write those with ``set_qpos``.
        ShapeError
            ``position`` does not broadcast to ``(n, k)``.
        """
        sim = self._need()
        local = self._position_dofs(dofs)
        ids = _ids(env_ids)
        fields = ("qpos", "qvel") if zero_velocity else ("qpos",)
        rows = _rows(sim, fields, ids)
        n = rows["qpos"].shape[0]
        rows["qpos"][:, self._dof_qpos[local]] = _values(sim, position, n, local.size, "position")
        if zero_velocity:
            rows["qvel"][:, self._dof_cols[local]] = 0
        sim.write(env_ids=ids, **rows)

    def get_dofs_velocity(self, dofs: Any = None, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return dof velocities.

        Parameters
        ----------
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them; every dof by default.
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, k)``: the selected ``qvel`` columns.
        """
        sim = self._need()
        columns = self._dof_cols[self.dofs(dofs)]
        return sim.read("qvel", env_ids=env_ids)["qvel"][:, columns]

    def set_dofs_velocity(self, velocity: Any, dofs: Any = None, env_ids: Sequence[int] | None = None) -> None:
        """Write dof velocities.

        Parameters
        ----------
        velocity : array-like
            ``(n, k)`` or ``(k,)`` for the ``k`` selected dofs.
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them; every dof by default.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        ShapeError
            ``velocity`` does not broadcast to ``(n, k)``.
        """
        sim = self._need()
        columns = self._dof_cols[self.dofs(dofs)]
        ids = _ids(env_ids)
        rows = _rows(sim, ("qvel",), ids)
        rows["qvel"][:, columns] = _values(sim, velocity, rows["qvel"].shape[0], columns.size, "velocity")
        sim.write(env_ids=ids, **rows)

    def get_dofs_force(self, dofs: Any = None, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the generalized force the actuators applied to each dof in the last step.

        Parameters
        ----------
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them; every dof by default.
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, k)``: the selected ``qfrc_actuator`` columns, as computed by the last step or forward.
        """
        sim = self._need()
        columns = self._dof_cols[self.dofs(dofs)]
        return sim.read("qfrc_actuator", env_ids=env_ids)["qfrc_actuator"][:, columns]

    # ------------------------------------------------------------------ base pose and velocity

    def get_pos(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world position of the base link.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)``. A free base reads it from ``qpos`` (exact for the current state); any other base
            reads ``xpos`` from the last kinematics pass.
        """
        sim = self._need()
        if self._free is not None:
            a = self._free[0]
            return sim.read("qpos", env_ids=env_ids)["qpos"][:, a:a + 3]
        return sim.read("xpos", env_ids=env_ids)["xpos"][:, self._root]

    def get_quat(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world orientation of the base link as a quaternion ``(w, x, y, z)``.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, 4)``. A free base reads it from ``qpos`` as stored (exact for the current state); any
            other base reads ``xquat`` from the last kinematics pass.
        """
        sim = self._need()
        if self._free is not None:
            a = self._free[0]
            return sim.read("qpos", env_ids=env_ids)["qpos"][:, a + 3:a + 7]
        return sim.read("xquat", env_ids=env_ids)["xquat"][:, self._root]

    def get_vel(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world-frame linear velocity of the base link origin.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)``. A free base reads it from ``qvel`` (exact for the current state). A base welded to
            the world gives zeros. Any other base uses ``cvel``, ``xpos`` and ``subtree_com`` from the last
            kinematics pass.
        """
        return self._base_velocity(env_ids)[1]

    def get_ang(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world-frame angular velocity of the base link.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, 3)``. A free base reads it from ``qvel`` and rotates it from the body frame to the world
            frame with the ``qpos`` quaternion (exact for the current state). A base welded to the world
            gives zeros. Any other base uses ``cvel`` from the last kinematics pass.
        """
        return self._base_velocity(env_ids)[0]

    def set_pos(self, pos: Any, env_ids: Sequence[int] | None = None, *, zero_velocity: bool = False) -> None:
        """Move a free base to a world position.

        Parameters
        ----------
        pos : array-like
            ``(n, 3)`` or ``(3,)``.
        env_ids : sequence of int, optional
            Environments to write; all by default.
        zero_velocity : bool, optional
            Also set the six base velocities (the free joint's ``qvel``) to zero.

        Raises
        ------
        ControlError
            The base link has no free joint; move such an entity through its joints or the model.
        ShapeError
            ``pos`` does not broadcast to ``(n, 3)``.
        """
        sim = self._need()
        a, d = self._free_base("set_pos")
        ids = _ids(env_ids)
        rows = _rows(sim, ("qpos", "qvel") if zero_velocity else ("qpos",), ids)
        rows["qpos"][:, a:a + 3] = _values(sim, pos, rows["qpos"].shape[0], 3, "pos")
        if zero_velocity:
            rows["qvel"][:, d:d + 6] = 0
        sim.write(env_ids=ids, **rows)

    def set_quat(self, quat: Any, env_ids: Sequence[int] | None = None, *, zero_velocity: bool = False) -> None:
        """Turn a free base to a world orientation.

        Parameters
        ----------
        quat : array-like
            ``(n, 4)`` or ``(4,)`` quaternions ``(w, x, y, z)``; they are normalised before writing.
        env_ids : sequence of int, optional
            Environments to write; all by default.
        zero_velocity : bool, optional
            Also set the six base velocities (the free joint's ``qvel``) to zero.

        Raises
        ------
        ControlError
            The base link has no free joint.
        ShapeError
            ``quat`` does not broadcast to ``(n, 4)``.
        InvalidArgumentError
            A quaternion is zero or not finite.
        """
        sim = self._need()
        a, d = self._free_base("set_quat")
        ids = _ids(env_ids)
        rows = _rows(sim, ("qpos", "qvel") if zero_velocity else ("qpos",), ids)
        value = np.array(_values(sim, quat, rows["qpos"].shape[0], 4, "quat"))
        norm = np.linalg.norm(value, axis=-1, keepdims=True)
        if not np.all(np.isfinite(norm)) or np.any(norm == 0):
            from neuron_sim.errors import InvalidArgumentError

            raise InvalidArgumentError("quat must be finite and nonzero")
        rows["qpos"][:, a + 3:a + 7] = value / norm
        if zero_velocity:
            rows["qvel"][:, d:d + 6] = 0
        sim.write(env_ids=ids, **rows)

    def get_links_pos(self, links: Any = None, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world positions of link frames.

        Parameters
        ----------
        links : str, int or sequence of them, optional
            Link names (with or without the prefix) or entity-local link indices; every link by default.
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, k, 3)``: ``xpos`` of the selected bodies from the last kinematics pass.
        """
        sim = self._need()
        return sim.read("xpos", env_ids=env_ids)["xpos"][:, self._link_ids(links)]

    def get_links_quat(self, links: Any = None, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world orientations of link frames as quaternions ``(w, x, y, z)``.

        Parameters
        ----------
        links : str, int or sequence of them, optional
            Link names (with or without the prefix) or entity-local link indices; every link by default.
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, k, 4)``: ``xquat`` of the selected bodies from the last kinematics pass.
        """
        sim = self._need()
        return sim.read("xquat", env_ids=env_ids)["xquat"][:, self._link_ids(links)]

    def get_sites_pos(self, sites: Any = None, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the world positions of sites on the entity's bodies.

        Parameters
        ----------
        sites : str, int or sequence of them, optional
            Site names (with or without the prefix) or entity-local site indices (positions in
            :attr:`sites`); every site by default.
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, k, 3)``: ``site_xpos`` of the selected sites from the last kinematics pass.

        Raises
        ------
        UnknownNameError
            A name is not a site of the entity; the message suggests close names.
        OutOfRangeError
            An index is not in ``range(len(sites))``.
        InvalidTypeError
            A selector is neither a string nor an integer.
        """
        sim = self._need()
        columns = self._site_columns(sites)
        return sim.read("site_xpos", env_ids=env_ids)["site_xpos"][:, columns]

    # ------------------------------------------------------------------ control

    def get_ctrl(self, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Return the raw controls of the entity's actuators.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to read; all by default.

        Returns
        -------
        numpy.ndarray
            ``(n, w)``: the ``ctrl`` columns of the entity's actuators in actuator order, where ``w`` is the
            total number of control values of those actuators.
        """
        sim = self._need()
        return sim.read("ctrl", env_ids=env_ids)["ctrl"][:, self._ctrl_cols]

    def control(self, ctrl: Any, env_ids: Sequence[int] | None = None) -> None:
        """Write the raw controls of the entity's actuators.

        Parameters
        ----------
        ctrl : array-like
            ``(n, w)`` or ``(w,)`` in the order of ``get_ctrl``. Values are written as given; the engine
            clamps them to each actuator's control range when that range is limited.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        ControlError
            The entity has no actuators.
        ShapeError
            ``ctrl`` does not broadcast to ``(n, w)``.
        """
        sim = self._need()
        if not self._ctrl_cols.size:
            from neuron_sim.errors import ControlError

            raise ControlError(f"entity {self.name!r} has no actuators")
        ids = _ids(env_ids)
        rows = _rows(sim, ("ctrl",), ids)
        rows["ctrl"][:, self._ctrl_cols] = _values(sim, ctrl, rows["ctrl"].shape[0], self._ctrl_cols.size, "ctrl")
        sim.write(env_ids=ids, **rows)

    def control_kinds(self) -> dict[str, tuple[str, ...]]:
        """Return, for every dof, the kinds of the actuators that drive it.

        Returns
        -------
        dict of str to tuple of str
            Dof name to kinds in actuator id order, without repeats; an empty tuple when no joint actuator
            drives the dof. Kinds: ``"position"`` (a servo with ``kp``: ``gain = kp``, ``bias = -kp * length
            - kv * velocity``), ``"velocity"`` (``gain = kv``, ``bias = -kv * velocity``), ``"force"`` (a
            motor: fixed gain, no bias) and ``"other"`` (anything else, including every actuator on a ball
            or free joint; ``control`` still writes those).
        """
        self._need()
        return dict(zip(self._dof_names, self._kinds, strict=True))

    def control_dofs_position(self, target: Any, dofs: Any = None, env_ids: Sequence[int] | None = None) -> None:
        """Set position targets through the entity's position actuators.

        Parameters
        ----------
        target : array-like
            ``(n, k)`` or ``(k,)`` joint angles (radians) or slide positions for the ``k`` selected dofs.
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them. ``None`` selects every dof that has a position actuator.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        ControlError
            The entity has no position actuator, or a selected dof has none (the message lists each such dof
            and the kinds it has).
        ShapeError
            ``target`` does not broadcast to ``(n, k)``.

        Notes
        -----
        The control written is ``gear * target`` (minus ``bias[0] / gain`` when the servo has a constant
        bias), so the servo holds the joint at ``target``. When a dof has two position actuators the first by
        id is used. Only ``ctrl`` columns of the chosen actuators change; the control range still applies.
        """
        self._control("position", target, dofs, env_ids)

    def control_dofs_velocity(self, target: Any, dofs: Any = None, env_ids: Sequence[int] | None = None) -> None:
        """Set velocity targets through the entity's velocity actuators.

        Parameters
        ----------
        target : array-like
            ``(n, k)`` or ``(k,)`` joint velocities for the ``k`` selected dofs.
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them. ``None`` selects every dof that has a velocity actuator.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        ControlError
            The entity has no velocity actuator, or a selected dof has none.
        ShapeError
            ``target`` does not broadcast to ``(n, k)``.

        Notes
        -----
        The control written is ``gear * target`` (minus ``bias[0] / gain`` when the actuator has a constant
        bias). When a dof has two velocity actuators the first by id is used.
        """
        self._control("velocity", target, dofs, env_ids)

    def control_dofs_force(self, force: Any, dofs: Any = None, env_ids: Sequence[int] | None = None) -> None:
        """Apply generalized forces (torques on hinges) through the entity's motors.

        Parameters
        ----------
        force : array-like
            ``(n, k)`` or ``(k,)`` joint forces for the ``k`` selected dofs.
        dofs : str, int or sequence of them, optional
            Dof selectors as ``dofs()`` takes them. ``None`` selects every dof that has a force actuator.
        env_ids : sequence of int, optional
            Environments to write; all by default.

        Raises
        ------
        ControlError
            The entity has no force actuator, or a selected dof has none.
        ShapeError
            ``force`` does not broadcast to ``(n, k)``.

        Notes
        -----
        The control written is ``force / (gain * gear)``, so the joint receives ``force`` (before the
        actuator's force and control ranges apply). When a dof has two motors the first by id is used.
        """
        self._control("force", force, dofs, env_ids)

    def inverse_kinematics(self, link: Any, pos: Any = None, quat: Any = None, *, local_pos: Any = None,
                           dofs: Any = None, env_ids: Sequence[int] | None = None, init_qpos: Any = None,
                           iters: int = 100, tol: float = 1e-4, damping: float = 1e-2, step_size: float = 1.0,
                           max_step: float | None = 0.5, pos_weight: float = 1.0, rot_weight: float = 1.0,
                           respect_limits: bool = True, apply: bool = False,
                           device: str | None = None) -> IKResult:
        """Find joint positions that bring links of this entity to world-frame targets, in every environment.

        Damped least squares over all selected environments at once: each step moves the selected hinge and
        slide dofs by ``J^T (J J^T + damping^2 I)^-1 e`` (or the normal-equation form when there are more
        target rows than dofs), where ``e`` is the weighted pose error of the targets and ``J`` its Jacobian.
        This is ``ns.robotics.inverse_kinematics(entity, ...)`` on this handle.

        Parameters
        ----------
        link : str, int or sequence of them
            The target link, or ``L`` links for a multi-link target: names (with or without the entity prefix)
            or entity-local link indices, as ``link()`` takes them.
        pos : array-like, optional
            Position targets in metres, world frame: ``(3,)`` (the same for every link and environment),
            ``(L, 3)`` or ``(n, L, 3)``; when ``link`` is one name or index, also ``(n, 3)`` (one target per
            environment). A row of NaN leaves that link without a position target.
        quat : array-like, optional
            Orientation targets ``(w, x, y, z)``, world frame: ``(4,)``, ``(L, 4)`` or ``(n, L, 4)``; for one
            link also ``(n, 4)``. Normalised here. A row of NaN leaves that link without an orientation target.
            At least one of ``pos`` and ``quat`` is needed.
        local_pos : array-like, optional
            ``(3,)`` or ``(L, 3)`` metres: the point in each link frame that should reach ``pos``; default the
            link origin.
        dofs : str, int or sequence of them, optional
            The dofs the solver may move, as ``dofs()`` takes them; default every hinge and slide dof of the
            entity. Ball and free joints are not moved.
        env_ids : sequence of int, optional
            Environments to solve, in the order of the result rows; all by default.
        init_qpos : array-like, optional
            Starting point: ``(n_qpos,)`` or ``(n, n_qpos)`` in the order of ``get_qpos``; default the current
            ``qpos``.
        iters : int, optional
            Largest number of update steps.
        tol : float, optional
            Convergence threshold on ``IKResult.error``, in metres and radians.
        damping : float, optional
            Damping of the least-squares step; larger values give shorter, steadier steps near singular poses.
        step_size : float, optional
            Factor on each step.
        max_step : float or None, optional
            Longest step, as the Euclidean norm of the joint change in radians or metres; ``None`` for no limit.
        pos_weight, rot_weight : float, optional
            Weights of the position rows (per metre) and the orientation rows (per radian) in the solve. The
            reported errors are not weighted.
        respect_limits : bool, optional
            Clamp limited joints to their range after every step; the start is clamped too.
        apply : bool, optional
            Write the answer to the simulation (``set_qpos(result.qpos, env_ids, zero_velocity=True)``, then
            ``sim.forward()``). By default the state is left unchanged; on ``"trainium"`` the derived fields
            are recomputed by a forward pass (see ``device``).
        device : str, optional
            Where the link poses and Jacobians are computed: ``None`` (the simulation's device), ``"cpu"`` (the
            NumPy reference, float64, any simulation), ``"simulator"`` (the NKI kernels in the NKI simulator,
            any float32 simulation) or ``"trainium"`` (the NeuronCore that holds the simulation, with one
            environment per partition). On ``"cpu"`` and ``"simulator"`` nothing of the simulation changes. On
            ``"trainium"`` the candidate joint positions are written to the simulation: its state (``qpos``,
            ``qvel``, ``act``, ``ctrl``, ...) is saved before and restored after, and a last forward pass
            recomputes the derived fields (body poses, contacts, sensor values, forces) from it, so fields read
            right after a step hold forward-pass values afterwards. The small linear solve of each step always
            runs on the host in float64.

        Returns
        -------
        IKResult
            One row per selected environment: ``qpos`` ``(n, n_qpos)`` in the simulation dtype and the order
            of ``get_qpos`` (the best joint positions found; unselected dofs keep their start values),
            ``error`` ``(n,)`` (the largest over the links of ``sqrt(pos_error**2 + rot_error**2)``),
            ``pos_error`` and ``rot_error`` ``(n, L)`` in metres and radians, ``converged`` ``(n,)``
            (``error <= tol``) and ``iterations``.

        Raises
        ------
        NotBuiltError
            The handle is not bound yet.
        InvalidArgumentError
            Neither ``pos`` nor ``quat`` is given, every target row is NaN, a target quaternion is zero, a
            value is not finite, a setting is out of range, or ``env_ids`` repeats an environment on
            ``"trainium"`` (each environment is solved once per call there).
        InvalidTypeError
            ``iters`` is not an integer.
        ShapeError
            A target, ``local_pos`` or ``init_qpos`` has the wrong shape.
        ControlError
            A selected dof belongs to a ball or free joint, or no hinge or slide dof is selected.
        UnknownNameError, OutOfRangeError
            A link or dof name or index is not the entity's, or an environment id is out of range.
        DeviceError
            Unknown device, ``"simulator"`` on a float64 simulation, or ``"trainium"`` on a simulation that
            is not on trainium or keeps several environments per partition.

        Notes
        -----
        The links of one call share their dofs: the solver moves the whole chain to satisfy every target
        together, in the least-squares sense when they conflict. A target out of reach ends with
        ``converged`` false and the closest pose found. An environment whose starting ``qpos`` is not finite
        is left out of the solve: its ``qpos`` row is the start, its errors are NaN and ``converged`` is false.
        Example::

            result = arm.inverse_kinematics(["link4", "hand"], pos=[[0.2, 0.0, 0.5], [0.4, 0.1, 0.3]],
                                            quat=[[np.nan] * 4, [0.0, 1.0, 0.0, 0.0]])
            arm.set_qpos(result.qpos)
        """
        from neuron_sim.robotics.batched_ik import inverse_kinematics

        self._need()
        return inverse_kinematics(self, link, pos, quat, local_pos=local_pos, dofs=dofs, env_ids=env_ids,
                                  init_qpos=init_qpos, iters=iters, tol=tol, damping=damping, step_size=step_size,
                                  max_step=max_step, pos_weight=pos_weight, rot_weight=rot_weight,
                                  respect_limits=respect_limits, apply=apply, device=device)

    def __repr__(self) -> str:
        if self._sim is None:
            return f"Entity({self.name!r}, not built)"
        return (f"Entity({self.name!r}, links={len(self._link_names)}, dofs={len(self._dof_names)}, "
                f"actuators={len(self._actuator_names)})")

    # ------------------------------------------------------------------ private helpers

    def _find(self, table: dict[str, int], name: Any, kind: str, choices: Iterable[str]) -> int:
        if isinstance(name, str):
            for key in (name, self._strip(name)):
                if key in table:
                    return table[key]
        from neuron_sim.errors import UnknownNameError

        raise UnknownNameError(f"entity {self.name!r}: {_unknown(kind, name, choices)}")

    def _strip(self, name: str) -> str:
        prefix = self.prefix
        return name[len(prefix):] if prefix and name.startswith(prefix) else name

    def _dof_by_name(self, name: str) -> list[int]:
        for key in (name, self._strip(name)):
            if key in self._dof_index:
                return [self._dof_index[key]]
            if key in self._joint_index:
                return list(self._joint_infos[self._joint_index[key]].dofs)
        from neuron_sim.errors import UnknownNameError

        choices = set(self._dof_names) | set(self._joint_names)
        raise UnknownNameError(f"entity {self.name!r}: {_unknown('dof', name, choices)}")

    def _dof_by_index(self, item: Any) -> int:
        from neuron_sim.errors import InvalidTypeError, OutOfRangeError

        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
            raise InvalidTypeError(f"a dof is a name or an integer index, got {item!r}")
        if not 0 <= int(item) < len(self._dof_names):
            raise OutOfRangeError(f"dof index {int(item)} out of range; entity {self.name!r} has "
                                  f"{len(self._dof_names)} dofs")
        return int(item)

    def _link_ids(self, links: Any) -> np.ndarray:
        if links is None:
            return self._bodies
        from neuron_sim.errors import InvalidTypeError, OutOfRangeError

        result = []
        for item in _items(links):
            if isinstance(item, str):
                result.append(self._find(self._link_index, item, "link", self._link_names))
            elif isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
                raise InvalidTypeError(f"a link is a name or an integer index, got {item!r}")
            elif not 0 <= int(item) < self._bodies.size:
                raise OutOfRangeError(f"link index {int(item)} out of range; entity {self.name!r} has "
                                      f"{self._bodies.size} links")
            else:
                result.append(int(self._bodies[int(item)]))
        return np.asarray(result, dtype=np.intp)

    def _site_columns(self, sites: Any) -> np.ndarray:
        """Model site ids of site selectors (names or entity-local indices); every site for ``None``."""
        if sites is None:
            return self._site_ids
        from neuron_sim.errors import InvalidTypeError, OutOfRangeError

        result = []
        for item in _items(sites):
            if isinstance(item, str):
                result.append(self._find(self._site_index, item, "site", self._site_names))
            elif isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
                raise InvalidTypeError(f"a site is a name or an integer index, got {item!r}")
            elif not 0 <= int(item) < self._site_ids.size:
                raise OutOfRangeError(f"site index {int(item)} out of range; entity {self.name!r} has "
                                      f"{self._site_ids.size} sites")
            else:
                result.append(int(self._site_ids[int(item)]))
        return np.asarray(result, dtype=np.intp)

    def _position_dofs(self, dofs: Any) -> np.ndarray:
        if dofs is None:
            return np.flatnonzero(self._dof_qpos >= 0).astype(np.intp)
        local = self.dofs(dofs)
        bad = [self._dof_names[d] for d in local if self._dof_qpos[d] < 0]
        if bad:
            from neuron_sim.errors import ControlError

            raise ControlError(f"entity {self.name!r}: dofs {', '.join(map(repr, bad))} belong to ball or free "
                               "joints, which have no single position; use get_qpos and set_qpos for them")
        return local

    def _position_columns(self, dofs: Any) -> np.ndarray:
        return self._dof_qpos[self._position_dofs(dofs)]

    def _free_base(self, what: str) -> tuple[int, int]:
        if self._free is None:
            from neuron_sim.errors import ControlError

            raise ControlError(f"entity {self.name!r}: {what} needs a free base (a free joint on "
                               f"{self.base_link!r}); move this entity through its joints instead")
        return self._free

    def _base_velocity(self, env_ids: Sequence[int] | None) -> tuple[np.ndarray, np.ndarray]:
        """World angular and linear velocity of the base link origin, each ``(n, 3)``."""
        sim = self._need()
        if self._free is not None:
            a, d = self._free
            rows = sim.read("qpos", "qvel", env_ids=env_ids)
            quat = _normalise(rows["qpos"][:, a + 3:a + 7])
            qvel = rows["qvel"]
            return _rotate(quat, qvel[:, d + 3:d + 6]).astype(qvel.dtype), qvel[:, d:d + 3].copy()
        root = self._root
        if self._welded:
            n = sim.read("qpos", env_ids=env_ids)["qpos"].shape[0]
            zeros = np.zeros((n, 3), dtype=sim.dtype)
            return zeros, zeros.copy()
        rows = sim.read("cvel", "xpos", "subtree_com", env_ids=env_ids)
        cvel = rows["cvel"][:, root]
        ang = cvel[:, :3].copy()
        offset = rows["xpos"][:, root] - rows["subtree_com"][:, self._root_com]
        lin = cvel[:, 3:] + np.cross(ang, offset)
        return ang, lin.astype(cvel.dtype)

    def _control(self, kind: str, value: Any, dofs: Any, env_ids: Sequence[int] | None) -> None:
        sim = self._need()
        from neuron_sim.errors import ControlError

        drives = self._drives[kind]
        if dofs is None:
            local = sorted(drives)
            if not local:
                if kind == "position":
                    hint = "add it with Scene.add_robot(..., kp=...) or use control_dofs_force"
                elif kind == "velocity":
                    hint = "add it with Scene.add_robot(..., kv=...) or use control_dofs_force"
                else:
                    hint = 'add it with Scene.add_robot(..., control="force") or use control for raw controls'
                raise ControlError(f"entity {self.name!r} has no {kind} actuators; {hint}")
        else:
            local = [int(d) for d in self.dofs(dofs)]
            missing = [d for d in local if d not in drives]
            if missing:
                listed = "; ".join(f"{self._dof_names[d]!r} has {', '.join(self._kinds[d]) or 'no actuator'}"
                                   for d in dict.fromkeys(missing))
                raise ControlError(f"entity {self.name!r}: no {kind} actuator drives these dofs: {listed}. "
                                   f"Use the control_dofs_<kind> helper that matches, or control for raw controls")
        chosen = [drives[d] for d in local]
        columns = np.asarray([drive.column for drive in chosen], dtype=np.intp)
        scale = np.asarray([drive.scale for drive in chosen], dtype=np.float64)
        offset = np.asarray([drive.offset for drive in chosen], dtype=np.float64)
        ids = _ids(env_ids)
        rows = _rows(sim, ("ctrl",), ids)
        values = _values(sim, value, rows["ctrl"].shape[0], len(chosen), "target" if kind != "force" else "force")
        rows["ctrl"][:, columns] = values * scale + offset
        sim.write(env_ids=ids, **rows)


def lookup(sim: Sim, name: str) -> Entity | DeformableEntity:
    """Return the bound handle of one entity of ``sim``, cached on the simulation.

    Parameters
    ----------
    sim : Sim
        The simulation.
    name : str
        An entity name: a scene entity (a robot, an object or a deformable body), or the name of a top-level
        body when the simulation was not built from a scene.

    Returns
    -------
    Entity or DeformableEntity
        The same handle object on every call for the same simulation and name: the DeformableEntity for a
        body added with ``Scene.add_deformable`` (the handle ``Scene.build`` cached), an Entity for
        everything else. On a Sim made by ``Sim.fork`` or ``ns.load``, a deformable body has a new
        DeformableEntity bound to that Sim; the handle of the first Sim stays bound to the first Sim.

    Raises
    ------
    InvalidTypeError
        ``name`` is not a string (also a TypeError).
    UnknownNameError
        No entity has that name; the message suggests close names and lists all of them.
    StateError
        The name is a deformable body and the Sim keeps no handle for it (not made by ``Scene.build``,
        ``Sim.fork`` or ``ns.load``); also a ValueError.
    """
    if not isinstance(name, str):
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"entity name must be a string; got {type(name).__name__}")
    handles = sim._handles
    cached = handles.get(("entity", name))
    if cached is not None and cached._sim is sim:
        return cached
    if cached is not None and _is_deformable(cached):
        entity = _deformable_on(cached, sim)
        handles[("entity", name)] = entity
        return entity
    specs = sim._entity_specs
    if isinstance(name, str) and name in specs:
        prefix, roots = specs[name]
        if not prefix and not roots:
            from neuron_sim.errors import StateError

            raise StateError(f"entity {name!r} is a deformable body and this Sim keeps no handle for it; use the "
                             "handle Scene.add_deformable returned, or sim.entity on the Sim Scene.build made")
        entity = Entity(name, roots=tuple(roots), prefix=prefix)
    elif isinstance(name, str) and name and name in _top_level(sim):
        entity = Entity(name, roots=(name,))
    else:
        from neuron_sim.errors import UnknownNameError

        raise UnknownNameError(_unknown("entity", name, sim.entities()))
    entity._bind(sim)
    handles[("entity", name)] = entity
    return entity


def _is_deformable(handle: Any) -> bool:
    """True for a deformable handle: every entity handle a Sim caches is an Entity or a DeformableEntity."""
    return not isinstance(handle, Entity)


def _deformable_on(handle: DeformableEntity, sim: Sim) -> DeformableEntity:
    """A copy of the deformable handle ``handle`` bound to ``sim`` (``Sim.fork`` and ``ns.load``).

    A deformable handle reaches its points only through ``sim.solver(topic)``: its body record and views hold
    no simulation state, so the copy shares them and holds ``sim``. The attachment points cached for another
    simulation are dropped and computed again on first use.
    """
    bound = _copy(handle)
    bound._sim = sim
    bound._ties = None
    bound._ties_sim = None
    return bound


def _unknown(kind: str, name: Any, choices: Iterable[str]) -> str:
    """The message ``errors.unknown`` builds for an unknown name (imported here, inside the function)."""
    from neuron_sim.errors import unknown

    return unknown(kind, name, choices)


def _top_level(sim: Sim) -> tuple[str, ...]:
    """Named bodies whose parent is the world body."""
    model = sim._model
    names = model_names(model, "body")
    parent = np.asarray(model.body_parentid)
    return tuple(names[b] for b in range(1, len(names)) if int(parent[b]) == 0 and names[b])


def _classify(model: Any, a: int, joint_type: JointType) -> tuple[str, _Drive | None]:
    """Kind of joint actuator ``a`` and, for the three driven kinds, how a target maps to its control."""
    if int(model.actuator_ctrlnum[a]) != 1 or joint_type not in (JointType.HINGE, JointType.SLIDE):
        return "other", None
    if int(model.actuator_dyntype[a]) not in _STEADY_DYNAMICS:
        return "other", None
    gaintype, biastype = int(model.actuator_gaintype[a]), int(model.actuator_biastype[a])
    if gaintype != GainType.FIXED:
        return "other", None
    gain = float(model.actuator_gainprm[a, 0])
    bias = np.asarray(model.actuator_biasprm[a], dtype=np.float64)
    gear = float(model.actuator_gear[int(model.actuator_outadr[a]), 0])
    column = int(model.actuator_ctrladr[a])
    if biastype == BiasType.NONE:
        if gain * gear != 0:
            return "force", _Drive(a, column, 1.0 / (gain * gear), 0.0)
        return "other", None
    if biastype != BiasType.AFFINE or gain == 0 or gear == 0:
        return "other", None
    if bias[1] != 0 and np.isclose(bias[1], -gain):
        return "position", _Drive(a, column, gear, -bias[0] / gain)
    if bias[1] == 0 and np.isclose(bias[2], -gain):
        return "velocity", _Drive(a, column, gear, -bias[0] / gain)
    return "other", None


def _keyframe_values(sim: Sim, name: str, joints: Sequence[int], qpos_cols: np.ndarray,
                     dof_cols: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Keyframe name -> ``(qpos, qvel)`` float64 start pose of entity ``name`` with model joints ``joints``.

    The arrays follow the entity's ``qpos_cols`` and ``dof_cols`` (joint by joint, in the order of
    ``joints``). When ``Scene.add_robot`` kept the keyframes of the robot file (``sim._keyframes[name]``,
    empty when the file has none), each keyframe maps a joint key to its values: the full model name of a
    named joint, or ``(full body name, rank of the joint among the joints of that body)``. A joint is looked
    up by its name first, then by its body and rank (``add_robot`` names unnamed controlled joints after it
    read the keyframes). Joints that are not covered keep ``qpos0`` and zero velocity. Otherwise the model's
    own keyframes are sliced to the entity; an unnamed model keyframe ``k`` is called ``"key<k>"``.
    """
    model = sim._model
    jnt_type = np.asarray(model.jnt_type).reshape(-1)
    kept = sim.__dict__.get("_keyframes") or {}
    poses = kept.get(name) if isinstance(kept, dict) else None
    if poses is not None:
        joint_full = model_names(model, "joint")
        body_full = model_names(model, "body")
        jnt_bodyid = np.asarray(model.jnt_bodyid).reshape(-1)
        start = np.asarray(model.qpos0, dtype=np.float64).reshape(-1)[qpos_cols]
        keys, rank = [], {}
        for j in joints:
            body = int(jnt_bodyid[j])
            order = rank.get(body, 0)
            rank[body] = order + 1
            options = [joint_full[j]] if joint_full[j] else []
            if body_full[body]:
                options.append((body_full[body], order))
            keys.append(options)
        result = {}
        for key_name, pose in poses.items():
            qpos, qvel = start.copy(), np.zeros(dof_cols.size, dtype=np.float64)
            q_at = d_at = 0
            for j, options in zip(joints, keys, strict=True):
                kind = JointType(int(jnt_type[j]))
                nq, nv = _JOINT_QPOS[kind], _JOINT_DOFS[kind]
                for key in options:
                    values = pose.get("qpos", {}).get(key)
                    if values is not None and len(values) == nq:
                        qpos[q_at:q_at + nq] = values
                        velocity = pose.get("qvel", {}).get(key)
                        if velocity is not None and len(velocity) == nv:
                            qvel[d_at:d_at + nv] = velocity
                        break
                q_at, d_at = q_at + nq, d_at + nv
            result[str(key_name)] = (qpos, qvel)
        return result
    nkey = int(getattr(model, "nkey", 0) or 0)
    if not nkey:
        return {}
    key_names = model_names(model, "key")
    key_qpos = np.asarray(model.key_qpos, dtype=np.float64).reshape(nkey, -1)
    key_qvel = np.asarray(model.key_qvel, dtype=np.float64).reshape(nkey, -1)
    result = {}
    for k in range(nkey):
        label = key_names[k] if k < len(key_names) and key_names[k] else f"key{k}"
        result.setdefault(label, (key_qpos[k, qpos_cols].copy(), key_qvel[k, dof_cols].copy()))
    return result


def _subtree(parentid: np.ndarray, roots: Iterable[int]) -> list[int]:
    """Body ids of ``roots`` and every body below them, in id order (a parent id is below its children's)."""
    inside = np.zeros(len(parentid), dtype=bool)
    for root in roots:
        inside[int(root)] = True
    for body in range(1, len(parentid)):
        if inside[int(parentid[body])]:
            inside[body] = True
    inside[0] = False
    return [int(b) for b in np.flatnonzero(inside)]


def _index_table(local: Sequence[str], full: Sequence[str], values: Iterable[int]) -> dict[str, int]:
    """Name to value for both the short and the full names (short names win a clash)."""
    values = list(values)
    table = {name: value for name, value in zip(full, values, strict=True) if name}
    table.update({name: value for name, value in zip(local, values, strict=True)})
    return table


def _items(selector: Any) -> list[Any]:
    """A single name or index as a one-item list; any other iterable as a list."""
    if isinstance(selector, (str, Integral, np.integer)):
        return [selector]
    if isinstance(selector, np.ndarray):
        return list(selector.reshape(-1).tolist())
    try:
        return list(selector)
    except TypeError:
        from neuron_sim.errors import InvalidTypeError

        raise InvalidTypeError(f"expected a name, an index or a sequence of them, got {selector!r}") from None


def _ids(env_ids: Sequence[int] | None) -> np.ndarray | None:
    """``env_ids`` as an array so it can be passed to both the read and the write of a setter."""
    return None if env_ids is None else np.asarray(env_ids)


def _rows(sim: Sim, fields: tuple[str, ...], ids: np.ndarray | None) -> dict[str, np.ndarray]:
    """Whole rows of ``fields`` for the selected environments, writable and in the simulation dtype."""
    rows = sim.read(*fields, env_ids=ids)
    return {name: np.array(rows[name], dtype=sim.dtype, order="C") for name in fields}


def _values(sim: Sim, value: Any, n: int, k: int, what: str) -> np.ndarray:
    """``value`` cast to the simulation dtype and broadcast to ``(n, k)``.

    A ragged sequence or a shape that does not broadcast raises ``ShapeError``; a value that is not numbers
    (a string such as ``"1.0x"``, a dict) raises ``InvalidTypeError``. Both messages name ``what``.
    """
    from neuron_sim.errors import InvalidTypeError, ShapeError

    try:
        array = np.asarray(value, dtype=sim.dtype)
    except (TypeError, ValueError):
        try:
            np.asarray(value)
        except ValueError:
            raise ShapeError(f"{what} must have shape ({n}, {k}) or ({k},), got a ragged sequence") from None
        raise InvalidTypeError(f"{what} must be numbers, got {value!r}") from None
    try:
        return np.broadcast_to(array, (n, k))
    except ValueError:
        raise ShapeError(f"{what} must have shape ({n}, {k}) or ({k},), got {array.shape}") from None


def _normalise(q: np.ndarray) -> np.ndarray:
    """Unit quaternions along the last axis; a zero quaternion becomes the identity."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    identity = np.zeros_like(q)
    identity[..., 0] = 1.0
    return np.where(norm > 0, q / np.where(norm > 0, norm, 1.0), identity)


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` (``(..., 3)``) by unit quaternions ``q`` (``(..., 4)``, ``w, x, y, z``)."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)
