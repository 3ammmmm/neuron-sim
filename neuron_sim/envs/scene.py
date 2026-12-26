"""A per-top-level-body view over one Sim; to compose a scene from robot files and shapes, use ``ns.Scene``.

This module is older than ``ns.Scene`` and ``ns.Entity`` and is unrelated to them: its ``Scene`` and
``Entity`` share their names only. New code should use ``ns.Scene`` (builder) and ``sim.entity(name)``
(``ns.Entity`` handles); this view stays for existing code and for the saved episode files that name it.

Build once from a Sim source. Each named top-level body owns its entire
subtree. Joint coordinates follow model order (including quaternion entries),
and raw controls follow actuator order, not joint order. Only joint and
joint-in-parent transmissions are supported. No dynamic entity creation,
controller synthesis, rendering or device fallback is provided.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.runtime.loader import compile_source
from neuron_sim.sim import Sim, device_code
from neuron_sim.types import TrnType


def _assign(batch, columns, values, label):
    values = np.asarray(values)
    shape = (len(batch), len(columns))
    if values.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {values.shape}")
    if values.dtype.kind not in "iuf":
        raise TypeError(f"{label} must contain real numbers")
    batch[:, columns] = values


@dataclass(frozen=True)
class Entity:
    """A fixed selection of columns, with the environment axis always first (not ``ns.Entity``)."""

    name: str
    _sim: Sim
    qpos_indices: tuple[int, ...]
    qvel_indices: tuple[int, ...]
    ctrl_indices: tuple[int, ...]

    def get_joint_state(self):
        """Return detached qpos and qvel batches; their widths may differ."""
        state = self._sim.read("qpos", "qvel")
        return {"qpos": state["qpos"][:, self.qpos_indices], "qvel": state["qvel"][:, self.qvel_indices]}

    def set_joint_state(self, qpos, qvel):
        state = self._sim.read("qpos", "qvel")
        _assign(state["qpos"], self.qpos_indices, qpos, f"{self.name}.qpos")
        _assign(state["qvel"], self.qvel_indices, qvel, f"{self.name}.qvel")
        self._sim.write(**state)


def _columns(addresses, width, joints):
    ends = (*addresses[1:], width)
    return tuple(column for joint in joints for column in range(addresses[joint], ends[joint]))


class Scene:
    """A float32 batch backed by one public Sim on "cpu", "simulator" or "trainium" (not ``ns.Scene``).

    The device is checked first; an unknown name raises DeviceError (a ValueError). The older device
    names are accepted too.
    """

    def __init__(self, source, nenv=1, device="cpu"):
        device_code(device)
        model = compile_source(source)
        self.sim = Sim(model, nenv=nenv, device=device)
        roots = model.body_rootid[model.jnt_bodyid]
        if not np.isin(model.actuator_trntype, [TrnType.JOINT, TrnType.JOINTINPARENT]).all():
            raise NotImplementedError("Scene supports only joint and joint-in-parent actuators")
        actuator_roots = roots[model.actuator_trnid[:, 0]]
        self._entities = {}
        for root in range(1, model.nbody):
            if model.body_parentid[root] != 0:
                continue
            name = model.body(root).name
            if not name:
                raise ValueError("Scene requires named top-level bodies")
            joints = np.flatnonzero(roots == root)
            self._entities[name] = Entity(
                name, self.sim,
                _columns(model.jnt_qposadr, model.nq, joints),
                _columns(model.jnt_dofadr, model.nv, joints),
                tuple(np.flatnonzero(actuator_roots == root).tolist()),
            )

    def get_entity(self, name):
        if name not in self._entities:
            raise KeyError(f"unknown entity {name!r}")
        return self._entities[name]

    def set_controls(self, controls):
        """Commit a mapping of names to (nenv, entity actuator count) arrays atomically."""
        ctrl = self.sim.read("ctrl")["ctrl"]
        for name, values in controls.items():
            _assign(ctrl, self.get_entity(name).ctrl_indices, values, f"{name}.ctrl")
        self.sim.write(ctrl=ctrl)

    def step(self, n=1):
        self.sim.step(n)
