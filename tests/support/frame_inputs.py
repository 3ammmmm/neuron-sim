"""Capture actual step boundaries for the specialty scorer, outside the timed measurement."""

from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

from neuron_sim.sim import Sim
from tests.support.frame_scoring import CONTACT, SOLVE, STATE, FrameKey, Replay, Sample, score_frames


@dataclass(frozen=True)
class CaseKey(FrameKey):
    case: str


@dataclass(frozen=True)
class FrameInputs:
    entry: dict
    actual: dict
    independent: dict
    replay: Replay


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(sim, names, nenv):
    batch = sim.read(*sorted(names))
    _require(batch.keys() == names, 'incomplete measured readback')
    for name, value in batch.items():
        _require(value.shape[:1] == (nenv,), f'wrong batch: {name}')
    return {name: value.copy() for name, value in batch.items()}


def _check_sample(sample, kind, key):
    _require(type(sample) is kind and sample.key == key and type(sample.key.frame) is int
             and type(sample.key.env) is int, f'expected {kind.__name__} for {key}')


def score_sequence(case, level, sim, *, model, mjm, measure, independent, replay, fields=None,
                   contact=False, solve=False, row_order=None):
    """Reset a warmed Sim and measure one level. Return samples, paired inputs and checks.

    measure has the signature of the extension case runner's measure; its return value is
    never an exit. independent(key) advances a separate trajectory and returns Sample.
    replay(key, entry) returns Replay with a pre-solve C source. Both use CaseKey. For
    noncanonical static row layouts, row_order(key, source, active_indices) supplies the
    same indices in C order. This collects no device attestation; the caller owns level
    selection and the records it keeps.
    """
    nenv, capability, name = case['nenv'], case['capability'], case['name']
    frames = case.get('frames', ({},))
    _require(isinstance(sim, Sim) and level in ('3', '4'), 'expected Sim and measured level')
    _require(type(nenv) is int and nenv > 0 and frames and name.strip() and capability.strip() and model.strip(),
             'invalid case')
    _require(callable(independent) and callable(replay), 'missing reference or replay')
    fields = dict(fields or {})
    exits = set(fields) | (set(CONTACT) if contact else set()) | (set(SOLVE) if solve else set())
    _require(exits and not set(fields).intersection(CONTACT + SOLVE), 'invalid exits')
    state = set(STATE) | ({'act'} if mjm.na else set())
    inputs = state | case['inputs'].keys() | set(case.get('read_inputs', ()))
    if mjm.nu:
        inputs.add('ctrl')
    for writes in frames:
        _require(not state.intersection(writes), 'frame overwrites state')
        inputs.update(writes)
    sim.reset()
    sim.write(**case['inputs'])
    samples, pairs = [], {}
    previous = None
    for frame, writes in enumerate(frames):
        if writes:
            sim.write(**writes)
        before = _read(sim, inputs, nenv)
        if previous is not None:
            for field in state:
                _require(np.array_equal(before[field], previous[field]), f'discontinuous {field}')
        sample = measure(sim, nenv, case['segments'])
        previous = _read(sim, exits | state | ({'efc_active'} if solve else set()), nenv)
        _require(np.array_equal(previous['time'], before['time'] + np.float32(mjm.opt.timestep)),
                 'expected one measured step')
        _require(not isinstance(sample, Sample), 'reference is not a measurement')
        samples.append(sample)
        for env in range(nenv):
            key = CaseKey(capability, level, model, env, frame, name)
            entry = {field: value[env].copy() for field, value in before.items()}
            actual = {field: previous[field][env].copy() for field in exits}
            reference = independent(key)
            _check_sample(reference, Sample, key)
            expected = deepcopy(reference.values)
            same = replay(key, deepcopy(entry))
            _check_sample(same, Replay, key)
            _require(getattr(same.source, 'model', None) is mjm, f'{key}: missing or wrong replay source')
            frozen = Replay(key, deepcopy(same.values), copy(same.source))
            if solve:
                active = np.flatnonzero(previous['efc_active'][env])
                rows = active if row_order is None else np.asarray(row_order(key, same.source, active.copy()))
                _require(rows.dtype.kind in 'iu' and rows.shape == (frozen.source.nefc,)
                         and np.array_equal(np.sort(rows), active), f'{key}: invalid solve rows')
                actual['efc_force'] = actual['efc_force'][rows]
            pairs[key] = FrameInputs(entry, actual, expected, frozen)

    keys = {FrameKey(capability, level, model, key.env, key.frame): key for key in pairs}
    entries, outputs, references, replays = [], [], [], []
    for index, key in keys.items():
        pair = pairs[key]
        entries.append(Sample(index, pair.entry))
        outputs.append(Sample(index, pair.actual))
        references.append(Sample(index, pair.independent))
        replays.append(Replay(index, pair.replay.values, pair.replay.source))
    checks = score_frames(
        capability=capability, level=level, model=model, mjm=mjm, nenv=nenv, nframe=len(frames), fields=fields,
        inputs=inputs, contact=contact, solve=solve, entries=entries, outputs=outputs,
        independent=references, replays=replays)
    return samples, pairs, {keys[index]: paths for index, paths in checks.items()}
