"""Continuous scene transactions and standalone public-step case runner inputs."""

from dataclasses import dataclass

import numpy as np

SOURCE = """
<mujoco>
  <option timestep="0.015625" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
  <default><joint type="slide"/><geom size=".1" mass="1"/></default>
  <worldbody>
    <body name="left"><joint name="lx" axis="1 0 0"/><joint name="ly" axis="0 1 0"/><geom/></body>
    <body name="lift" pos="3 0 0"><joint name="z"/><geom/></body>
    <body name="right" pos="6 0 0"><joint name="rx" axis="1 0 0"/><joint name="ry" axis="0 1 0"/><geom/></body>
  </worldbody>
  <actuator>
    <motor joint="ry"/><motor joint="lx"/><motor joint="z"/><motor joint="rx"/><motor joint="ly"/>
  </actuator>
</mujoco>
"""
JOINTS = {"left": (0, 1), "lift": (2,), "right": (3, 4)}
MOTORS = {"left": (1, 4), "lift": (2,), "right": (0, 3)}


@dataclass(frozen=True)
class Control:
    entity: str
    env_ids: tuple[int, ...]
    column: int
    values: np.ndarray


@dataclass(frozen=True)
class Frame:
    label: str
    writes: tuple[Control, ...]
    inputs: dict[str, np.ndarray]
    expected: dict[str, np.ndarray]
    local: dict[str, dict[str, np.ndarray]]


def reference(inputs):
    """Orthogonal unit-mass slides, motor forces projected into joint order."""
    timestep = np.float32(1 / 64)
    ctrl = inputs["ctrl"]
    qvel = inputs["qvel"] + timestep * ctrl[:, [1, 4, 2, 3, 0]]
    expected = dict(qpos=inputs["qpos"] + timestep * qvel, qvel=qvel,
                    time=inputs["time"] + timestep, ctrl=ctrl.copy())
    return expected, {key: dict(kind="exact") for key in expected}


def sequence(nenv, seed=0):
    """Rebuild fresh batches; each frame's inputs are after all writes, before its one step."""
    rng = np.random.default_rng(seed)
    rows = tuple(range(nenv))
    selected = tuple(dict.fromkeys((nenv - 1, 0, nenv // 2)))
    overlap = tuple(dict.fromkeys((nenv // 2, min(1, nenv - 1), nenv - 1)))
    tags = (rng.permutation(nenv).astype(np.float32) + 1) / 256

    def write(name, column, target, ids=rows):
        values = target + tags[list(ids)] if target else np.zeros(len(ids), np.float32)
        return Control(name, ids, column, values)

    schedule = (
        ("start", (write("right", 0, -4), write("left", 0, 2), write("lift", 0, 1),
                   write("right", 1, 3), write("left", 1, -2))),
        ("patch", (write("left", 1, 5, selected), write("right", 0, -3, overlap),
                   write("left", 0, -1, overlap), write("left", 1, 4, overlap))),
        ("hold", ()),
        ("withdraw", (write("right", 1, 0, selected), write("lift", 0, 0), write("left", 0, 0, overlap))),
        ("coast", ()),
        ("resume", (write("lift", 0, -2, selected), write("right", 1, -5, overlap))),
    )
    state = dict(qpos=tags[:, None] + np.arange(5, dtype=np.float32) / 8,
                 qvel=np.zeros((nenv, 5), np.float32), time=np.zeros(nenv, np.float32),
                 ctrl=np.zeros((nenv, 5), np.float32))
    for label, writes in schedule:
        inputs = {key: value.copy() for key, value in state.items()}
        for update in writes:
            motor = MOTORS[update.entity][update.column]
            inputs["ctrl"][list(update.env_ids), motor] = update.values
        state, _ = reference(inputs)
        local = {name: {key: state[key][:, columns] for key in ("qpos", "qvel")}
                 for name, columns in JOINTS.items()}
        yield Frame(label, writes, inputs, state, local)


def cases(capability, seed):
    """The case runner measures one Sim.step per case, not the host-side Scene transactions."""
    for nenv in (128, 129):
        for frame in sequence(nenv, seed):
            yield dict(name=f"scene_{nenv}_{frame.label}", capability=capability, source=SOURCE,
                       nenv=nenv, inputs=frame.inputs, outputs=tuple(frame.expected), reference=reference,
                       segments=("actuation", "integrate_euler"), models={"actuation": "arm", "integrate_euler": "arm"})
