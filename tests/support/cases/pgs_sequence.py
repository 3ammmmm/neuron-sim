"""Scripted solve boundaries. Only the two PGS caches cross frames."""

from copy import copy
from dataclasses import dataclass, replace
from functools import partial

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, EXTENSION, HISTORY
from neuron_sim.solver.pgs.pgs_solve import reference as pgs_solve
from neuron_sim.types import Data, Model

BALLS = ''.join(f'''<body pos="{index} 0 0"><joint type="slide" axis="0 0 1"/>
    <geom size=".25" mass="2" condim="1" contype="2" conaffinity="1"/></body>''' for index in range(3))
XML = f'''<mujoco>
  <custom><numeric name="max_contact_points" data="2"/></custom>
  <option gravity="0 0 -2" timestep=".0625" iterations="4" jacobian="dense" solver="Newton">
    <flag island="disable"/>
  </option>
  <worldbody>
    <geom type="plane" size="5 5 1" condim="1" contype="1" conaffinity="2"/>
    <body pos="-2 0 2">
      <joint type="slide" axis="0 0 1" range="-.25 .25"/>
      <geom size=".125" mass="2" contype="0" conaffinity="0"/>
      <body><joint axis="0 1 0" frictionloss="64"/>
        <geom pos=".5 0 0" size=".125" mass="1" contype="0" conaffinity="0"/></body>
    </body>{BALLS}
  </worldbody>
</mujoco>'''
CONTACTS = ((), (0, 1), (1, 2), (0, 2), (2,), (), (1, 2), ())
SIDES = (-1, -1, -1, 1, 1, 0, -1, 0)
EMPTY = 5


@dataclass(frozen=True)
class Frame:
    model: Model
    entry: Data
    source: np.ndarray
    contact_source: np.ndarray
    restored: Data
    exit: Data
    next_input: Data | None


def inputs(nenv, seed=0):
    rng = np.random.default_rng(seed)
    shape = (nenv, len(SIDES), 5)
    qpos = np.full(shape, .5, np.float32)
    qvel = rng.uniform(-.25, .25, shape).astype(np.float32)
    applied = rng.uniform(-1, 1, shape).astype(np.float32)
    qpos[..., 1] = rng.uniform(-1, 1, shape[:2])
    qvel[..., 2:] -= (1, 2, 3)
    for step, (side, contacts) in enumerate(zip(SIDES, CONTACTS, strict=True)):
        qpos[:, step, 0] = side * .3125
        qvel[:, step, 0] += side * .5
        qpos[:, step, np.array(contacts, dtype=int) + 2] = .125
    qpos[:, -1, 1] = 0
    qvel[:, -1, 1] = 32
    return dict(qpos=qpos, qvel=qvel, qfrc_applied=applied)


def assemble(mjm, values, step):
    """C pre-solve snapshots; suppress dry friction for the withdrawal frame only."""
    from tests.support.mujoco_reference import mjref

    source = copy(mjm)
    if step == EMPTY:
        source.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
    snapshots = []
    for lane in range(len(values['qpos'])):
        snapshot = mujoco.MjData(source)
        for name, value in values.items():
            getattr(snapshot, name)[:] = value[lane, step]
        mujoco.mj_fwdPosition(source, snapshot)
        mujoco.mj_fwdVelocity(source, snapshot)
        mujoco.mj_fwdActuation(source, snapshot)
        mujoco.mj_fwdAcceleration(source, snapshot)
        snapshot.efc_b.fill(0)
        snapshot.efc_force.fill(0)
        mjref.round_data_f32(snapshot)
        snapshots.append(snapshot)
    return source, snapshots


def _claims(live, keys, valid, old_keys):
    source = np.full(live.shape, -1, np.int32)
    for lane in range(len(live)):
        available = {}
        for old in np.flatnonzero(valid[lane]):
            available.setdefault(tuple(key[lane, old] for key in old_keys), old)
        for row in np.flatnonzero(live[lane]):
            source[lane, row] = available.pop(tuple(key[lane, row] for key in keys), -1)
    return source


def replay(model, entry):
    """Recompute both boundaries on a supplied pre-warm-start input."""
    state = IterativeStepState(model, entry)
    rows = state.mixed_rows
    keys = (entry.efc_type[:, rows], entry.efc_id[:, rows], np.broadcast_to(state.direction[rows], entry.pgs_id.shape))
    source = _claims(entry.efc_active[:, rows], keys, entry.pgs_valid,
                     (entry.pgs_type, entry.pgs_id, entry.pgs_direction))
    contact_source = _claims(state.valid, (entry.contact_cand,), entry.pgs_contact_valid, (entry.pgs_contact_id,))
    zero = replace(model, opt=replace(model.opt, iterations=0))
    return Frame(model, entry, source, contact_source, pgs_solve.run(zero, entry), pgs_solve.run(model, entry), None)


def sequence(values, iterations=4):
    """Rebuild from scratch, with history stored in a different order on alternate frames."""
    from tests.support.mujoco_reference import mjref

    mjm = mjref.round_model_f32(mujoco.MjModel.from_xml_string(XML))
    mjm.opt.iterations = iterations
    model = step_extension.with_extensions(loader.put_model(mjm), EXTENSION)
    frames = []
    for step in range(len(SIDES)):
        source, snapshots = assemble(mjm, values, step)
        data = loader.put_data(source, snapshots, model, np.float32)
        history = {}
        if frames:
            for name in HISTORY:
                value = getattr(frames[-1].exit, name)
                history[name] = np.roll(value, step % 2, axis=1) if value.ndim > 1 else value
        entry = launcher.bind_batch(model, data, **history)
        if frames:
            frames[-1] = replace(frames[-1], next_input=entry)
        frames.append(replay(model, entry))
    return tuple(frames)


def _reference(values):
    frames = sequence(values)
    outputs = {name: np.stack([getattr(frame.exit, name) for frame in frames], axis=1) for name in BINDING.writes}
    numeric = ('qacc', 'qfrc_constraint', 'pgs_impulse', 'pgs_contact_impulse')
    rules = {name: dict(kind='float' if name in numeric else 'exact') for name in outputs}
    return outputs, rules


def cases(capability, seed=0):
    """Sequence components, not single Sim.step cases (the runner rejects StepExtension)."""
    for nenv in (128, 129):
        yield dict(name=f'pgs_sequence_{nenv}', capability=capability, nenv=nenv, source=XML,
                   segments=(BINDING.segment,), extensions=(EXTENSION,), inputs=inputs(nenv, seed),
                   outputs=BINDING.writes, reference=_reference, sequence=sequence, rebuild=partial(inputs, nenv, seed))
