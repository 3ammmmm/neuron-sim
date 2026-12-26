"""Loaded pinned bars with asynchronous tip joints, for model-local reference advances."""

from functools import partial
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime import launcher, loader
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.constraint.maximal.supported_loop_step import reference as supported_loop_step
from tests.support.cases import loop_step_reference as bars

SOURCE = '''<mujoco><option timestep="0.03125" gravity="0 0 0"/>
    <worldbody><body pos="2 3 4" quat="0 0 0 1"><joint type="slide" axis="0 0 1"/>
    <geom size=".1" mass="1"/></body></worldbody></mujoco>'''
GRAPH = schema.LoopModel(3, bars.EDGES, np.arange(4), 40, 64)
PUBLIC = ('qpos', 'qvel', 'time')
OUTPUTS = PUBLIC + ('xpos', 'xquat') + schema.BINDING.writes
PHASES = (0, 1, 1, 0, 1, 3, 2)
PERIOD = len(PHASES)


class Frame(NamedTuple):
    number: int
    inputs: dict[str, np.ndarray]
    expected: dict[str, np.ndarray]
    recovery: bars.Frame


def paths(nenv, number):
    """Bit zero closes 1→2, bit one closes 2→1. Environment zero starts open."""
    phase = (np.arange(nenv) + number - 1) % PERIOD
    return (np.asarray(PHASES)[phase, None] & [1, 2]) != 0


def _inputs(public, recovery):
    data = schema.make_data(GRAPH, public.nenv, public.dtype)
    data.loop_inv_mass[:, 1:] = 1
    data.loop_inv_inertia[:, 1:] = 8 * np.eye(3)
    data.loop_kinematic[:, 0] = True
    data.loop_local_anchor[:] = bars.ANCHORS
    data.loop_resident[:, :2] = True
    data.loop_enabled[:] = recovery.valid
    for name, value in recovery.free._asdict().items():
        getattr(data, 'loop_' + name)[:] = value
    return {name: getattr(public, name).copy() for name in PUBLIC} | {
        name: getattr(data, name) for name in schema.BINDING.reads}


def initial_state(nenv, seed, dtype):
    previous = bars.initial_state(dtype, nenv)
    rng = np.random.default_rng(seed)
    previous.velocity[:, 1:, 1] += rng.integers(-8, 9, (nenv, 2)) / 128
    return previous


def _initial(model, nenv, seed, dtype):
    public = loader.make_data(model, nenv, dtype)
    rng = np.random.default_rng(seed)
    public.qpos[:] = rng.integers(-16, 17, public.qpos.shape) / 16
    public.qvel[:] = rng.integers(1, 17, public.qvel.shape) / 16
    return public, initial_state(nenv, seed, dtype)


def _advance(model, public, inputs):
    data = schema.make_data(GRAPH, public.nenv, public.dtype)
    result = supported_loop_step.run(GRAPH, data.replace(**{key: inputs[key] for key in schema.BINDING.reads}))
    baseline = launcher.run_plan(model, public, device='reference')
    expected = {key: getattr(result if key.startswith('loop_') else baseline, key).copy() for key in OUTPUTS}
    return baseline, expected


def sequence(nenv=7, seed=0, dtype=np.float32, frames=PERIOD):
    """Carry both recovered pose and physical speeds into the next free prediction."""
    model = loader.put_model(loader.compile_source(SOURCE))
    public, previous = _initial(model, nenv, seed, dtype)
    for number in range(1, frames + 1):
        recovery = bars.loop_step(previous, number, paths(nenv, number))
        inputs = _inputs(public, recovery)
        public, expected = _advance(model, public, inputs)
        previous = bars.State(*(value.copy() for value in recovery.state))
        yield Frame(number, inputs, expected, recovery)


def _reference(model, inputs):
    public = loader.make_data(model, len(inputs['qpos']), inputs['qpos'].dtype)
    public = public.replace(**{key: inputs[key] for key in PUBLIC})
    _, expected = _advance(model, public, inputs)
    rules = {key: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for key, value in expected.items()}
    return expected, rules


def cases(capability, seed):
    """Expose first-step exchanges; StepExtension is not supported by the trn extension case runner."""
    model = loader.put_model(loader.compile_source(SOURCE))
    for nenv in (7, 128, 129):
        public, previous = _initial(model, nenv, seed, np.float32)
        recovery = bars.loop_step(previous, 1, paths(nenv, 1))
        yield dict(name=f'closed_loop_{nenv}', capability=capability, source=SOURCE, nenv=nenv,
                   graph=GRAPH, extensions=(schema.ADVANCE,), segments=(schema.SEGMENT,), models={},
                   inputs=_inputs(public, recovery), outputs=OUTPUTS, reference=partial(_reference, model),
                   sequence=partial(sequence, nenv, seed))
