"""Continuous PBD/sleep fixtures, not a standalone Sim model."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from tests.support.cases.exchange_wakeup_reference import empty_history

MODEL = SimpleNamespace(nbody=5, nedge=3, nsupport=0, nattachment=0, dt=.5,
                        linear_threshold=2., angular_threshold=.25, sleep_duration=1.25)
SCENARIOS = ('single', 'separate', 'blocked', 'broken')
STEPS = 14
BODY = np.array([0, 0, 3], np.int32)
LINK = np.array([2**42 + 7, 2**42 + 2, 2**42 + 9], np.int64)


@dataclass(frozen=True)
class Frame:
    step: int
    exchange_inputs: dict
    sleep_inputs: object
    outputs: dict[str, np.ndarray]


def frames(scenario, nenv, seed=0, dtype=np.float32, *, exchange=pbd_rigid_exchange.run, advance=sleep_step.run):
    """Yield step inputs and observations; adapters must return fresh results like the NumPy references.

    Node predictions are prescribed displacements from the current COM. Only
    sleep_step integrates the rigid bodies. first_step is the first post-sleep
    advance per body, zero-based and -1 until observed.
    """
    if scenario not in SCENARIOS or nenv < 1:
        raise ValueError('expected a known scenario and positive batch size')
    state = empty_history(MODEL, nenv, dtype)
    state.edges[:] = [[1, 2], [3, 4], [0, 1]]
    state.valid.fill(True)
    state.xquat[..., 0] = 1
    state.xpos[..., 0] = np.arange(MODEL.nbody)
    state.inv_mass.fill(1)
    first = np.full(state.sleeping.shape, -1, np.int32)
    rng = np.random.default_rng(seed)
    start = 4 + np.arange(nenv) % 2
    amplitude = rng.integers(2, 7, (nenv, 3)).astype(dtype) / 16
    position = state.xpos[:, BODY].copy()
    mass = np.ones_like(amplitude)
    if scenario == 'blocked':
        mass[:, 0] = 0
        position[:, 0, 0] += amplitude[:, 0]
    history = None
    for step in range(STEPS):
        age = step - start
        enabled = np.ones_like(mass, bool)
        generation = np.zeros_like(mass, np.int64)
        drive = np.zeros_like(mass)
        drive[:, 0] = (age == 0) | (age == 1)
        if scenario == 'single':
            drive[:, 1] = age == 1
        elif scenario == 'blocked':
            enabled[:, 0] = drive[:, 0] != 0
        elif scenario == 'separate':
            drive[:, 2] = age == 2
        elif scenario == 'broken':
            enabled[:, 0] = (age < 1) | (age >= 5)
            generation[:, 0] = age >= 5
            drive[:, 0] = (age >= 0) & (age <= 5)
        predicted = state.xpos[:, BODY] + (drive * amplitude)[..., None] * np.eye(3, dtype=dtype)
        order = np.roll(np.arange(3, dtype=np.int32), step % 3)
        body = BODY[order]
        inputs = dict(timestep=MODEL.dt, position=position, predicted_position=predicted,
                      inv_mass=mass, valid=np.ones_like(enabled), xpos=state.xpos, xquat=state.xquat,
                      predicted_xpos=state.xpos, predicted_xquat=state.xquat,
                      body_inv_mass=np.zeros_like(state.inv_mass), inv_inertia=np.zeros_like(state.inv_inertia),
                      body_valid=~state.fixed, bindings=order[:, None], weights=np.ones_like(mass[..., None]),
                      body_id=body, local_anchor=np.zeros_like(position), compliance=np.full_like(mass, .75),
                      constraint_valid=enabled[:, order], iterations=1, node_id=np.arange(11, 14),
                      rigid_id=np.arange(21, 26), link_id=LINK[order], generation=generation[:, order], history=history)
        result = exchange(**inputs)
        reaction = -result.multiplier / MODEL.dt**2
        load = np.zeros_like(state.xfrc_applied)
        for slot, target in enumerate(body):
            load[:, target, :3] += reaction[:, slot]
        before = state.replace(xfrc_applied=load)
        state = advance(MODEL, before)
        first = np.where((first < 0) & state.first_awake, np.int32(step), first)
        history, position = result.history, result.position
        outputs = {name: getattr(state, name) for name in sleep_step.BINDING.writes}
        outputs.update(first_step=first, source=(load != 0).any(-1), load=load, reaction=reaction,
                       node_position=position, multiplier=result.multiplier,
                       previous_multiplier=result.previous_multiplier,
                       claimed_slot=result.claimed_slot, enabled=result.active, no_response=result.no_response[:, 0],
                       solved=history.valid, generation=history.generation)
        for name in ('link_id', 'node_id', 'rigid_id'):
            value = getattr(history, name)
            outputs[name] = np.broadcast_to(value, (nenv, *value.shape))
        yield Frame(step, inputs, before, outputs)


def check_frames(actual, expected):
    """Compare complete ordered traces, including release frames and consumed events."""
    worst = 0.
    count = 0
    for got, want in zip(actual, expected, strict=True):
        assert got.step == want.step == count and got.outputs.keys() == want.outputs.keys(), f'frame {want.step}'
        count += 1
        for name, target in want.outputs.items():
            value = got.outputs[name]
            label = f'frame {want.step}: {name}'
            assert value.shape == target.shape and value.dtype == target.dtype, label
            if target.dtype.kind != 'f' or name in ('quiet_time', 'xfrc_applied'):
                np.testing.assert_array_equal(value, target, err_msg=label, strict=True)
                continue
            if name in ('reaction', 'multiplier'):
                skipped = want.outputs['no_response']
                np.testing.assert_array_equal(value[skipped], target[skipped], err_msg=label)
            if name == 'node_position':
                fixed = want.exchange_inputs['inv_mass'] == 0
                np.testing.assert_array_equal(value[fixed], target[fixed], err_msg=label)
            eps = 16 * np.finfo(target.dtype).eps
            if name == 'multiplier':
                inputs = want.exchange_inputs
                nodes = inputs['predicted_position'][:, inputs['bindings'][:, 0]]
                rhs = inputs['xpos'][:, inputs['body_id']].astype(float) - nodes
                rhs[skipped] = 0
                lhs = 4 * value.astype(float)
                residual = np.max(abs(lhs - rhs) / (eps * (1 + abs(lhs) + abs(rhs))))
                assert residual <= 1, f'{label} residual: {residual}'
                worst = max(worst, float(residual))
            bound = eps * (1 + abs(target.astype(float)))
            ratio = np.max(abs(value.astype(float) - target) / bound)
            assert ratio <= 1, f'{label}: {ratio}'
            worst = max(worst, float(ratio))
    assert count == STEPS, 'incomplete trace'
    return worst
