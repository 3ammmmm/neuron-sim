"""Reusable scene inputs and full-batch reference frames from public Sim."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from neuron_sim.sim import Sim


def batch_model(reverse=False):
    bodies = [
        '<body name="left"><joint name="lift" type="slide"/><geom size=".1" mass="1"/></body>',
        """<body name="linkage" pos="2 0 0">
             <joint name="pivot" type="ball"/><geom size=".3" mass="2"/>
             <body name="finger" pos="0 0 .5">
               <joint name="curl" axis="0 1 0"/><geom size=".2" mass="1"/>
             </body>
           </body>""",
        '<body name="right" pos="4 0 0"><joint name="push" type="slide"/><geom size=".1" mass="1"/></body>',
    ]
    if reverse:
        bodies = bodies[1:] + bodies[:1]
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="0.015625" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
      <worldbody>{''.join(bodies)}</worldbody>
      <actuator>
        <motor name="flex" joint="curl"/>
        <motor name="thrust" joint="push"/>
        <motor name="yaw" joint="pivot" gear="0 0 1 0 0 0"/>
        <motor name="hoist" joint="lift"/>
        <motor name="roll" joint="pivot" gear="1 0 0 0 0 0"/>
      </actuator>
    </mujoco>""")


def named_columns(model):
    layout = {}
    for name, joints, motors in (
        ("left", [("lift", 1, 1)], ["hoist"]),
        ("right", [("push", 1, 1)], ["thrust"]),
        ("linkage", [("pivot", 4, 3), ("curl", 1, 1)], ["flex", "yaw", "roll"]),
    ):
        positions, velocities = [], []
        for joint, nq, nv in joints:
            start = int(model.joint(joint).qposadr[0])
            positions.extend(range(start, start + nq))
            start = int(model.joint(joint).dofadr[0])
            velocities.extend(range(start, start + nv))
        layout[name] = dict(qpos=positions, qvel=velocities, ctrl=[model.actuator(motor).id for motor in motors])
    return layout


@dataclass(frozen=True)
class Action:
    label: str
    rows: tuple[int, ...] = ()
    updates: dict = field(default_factory=dict)
    reset: bool = False
    steps: int = 0


def batch_actions(nenv):
    """Updates map entity -> field -> (ordered local columns, row-major values)."""
    rows = tuple(range(nenv))
    selected = (nenv - 1, 0) if nenv > 1 else (0,)
    offset = np.arange(nenv, dtype=np.float32)[:, None] / 128
    yield Action("initial state", rows, {
        "right": {"qpos": ([0], .5 + offset), "qvel": ([0], -.25 - offset)},
        "linkage": {
            "qpos": (range(5), np.column_stack((np.tile([.8, 0, .6, 0], (nenv, 1)), .25 + offset)).astype(np.float32)),
            "qvel": (range(4), offset + np.array([.1, -.2, .3, -.4], np.float32)),
        },
        "left": {"qpos": ([0], -.75 - offset), "qvel": ([0], .125 + offset)},
    })
    yield Action("targets", rows, {
        "right": {"ctrl": ([0], -2 - offset)},
        "left": {"ctrl": ([0], 3 + offset)},
        "linkage": {"ctrl": (range(3), offset + np.array([.5, -.75, .25], np.float32))},
    })
    yield Action("first step", steps=1)
    delta = offset[list(selected)]
    yield Action("local state", selected, {"linkage": {
        "qpos": ([4], -.5 - delta), "qvel": ([3, 0], delta + np.array([-.6, .7], np.float32)),
    }})
    yield Action("local targets", selected, {"linkage": {
        "ctrl": ([2, 0], delta + np.array([-1.25, 1.5], np.float32)),
    }})
    yield Action("hold", steps=2)
    yield Action("partial reset", selected, reset=True)
    yield Action("coast", steps=1)
    yield Action("new target", selected, {"left": {"ctrl": ([0], -4 - delta)}})
    yield Action("response", steps=1)


def reference_frames(model, nenv, actions, device="reference"):
    direct = Sim(model, nenv, device)
    columns = named_columns(model)
    for action in actions:
        if action.reset:
            direct.reset(env_ids=action.rows)
        elif action.steps:
            for _ in range(action.steps):
                direct.step()
        else:
            fields = {key for update in action.updates.values() for key in update}
            batch = direct.read(*fields, env_ids=action.rows)
            for name, update in action.updates.items():
                for key, (local, values) in update.items():
                    batch[key][:, [columns[name][key][index] for index in local]] = values
            direct.write(env_ids=action.rows, **batch)
        yield action, direct.read("qpos", "qvel", "ctrl", "time")
