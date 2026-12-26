"""Trusted extension cases, with measurement and comparison supplied by the caller.

cases(capability, seed) supplies case dictionaries plus extensions, initial
(all extension state), frames (one external write dict per step) and optional
read_inputs (extra public fields for replay). reference(entry) receives only
the pre-step snapshot and returns (expected outputs, comparison rules).
"""

from copy import deepcopy
from importlib import import_module
from keyword import iskeyword
from weakref import ref

import numpy as np

from neuron_sim.runtime import step_extension
from neuron_sim.sim import _WRITABLE

DEFAULT_MODULES = {'pbd': 'tests.chip.pbd.test_step_pbd', 'mpm': 'tests.chip.mpm.test_step_mpm',
                   'sph': 'tests.chip.sph.test_step_sph', 'cloth': 'tests.chip.cloth.test_step_cloth',
                   'fem': 'tests.chip.fem.test_step_fem', 'cable': 'tests.chip.cable.test_cable_resident'}
_DRIVES = _WRITABLE - {'qpos', 'qvel', 'act', 'time'}
_FIELDS = {'capability', 'name', 'source', 'nenv', 'segments', 'models', 'inputs', 'extensions',
           'initial', 'frames', 'outputs', 'reference'}
_RULES = {'float', 'exact', 'sum', 'decision', 'solve', 'quotient'}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def resolve_case_module(capability, case_module=None):
    _require(isinstance(capability, str) and capability.strip(), 'invalid capability')
    module = DEFAULT_MODULES.get(capability) if case_module is None else case_module
    _require(isinstance(module, str) and all(part.isidentifier() and not iskeyword(part)
                                            for part in module.split('.')), 'invalid or missing case module')
    return module


def _names(values, label):
    _require(isinstance(values, (tuple, list)) and all(isinstance(name, str) and name.isidentifier()
                                                       and not name.startswith('_') for name in values)
             and len(set(values)) == len(values), f'invalid {label}')


def _batch(values, nenv, label, dtype=None):
    _require(isinstance(values, dict), f'invalid {label}')
    for name, value in values.items():
        _require(isinstance(value, np.ndarray) and value.size and value.shape[:1] == (nenv,)
                 and value.dtype.kind in 'biuf' and (dtype is None or value.dtype == dtype), f'{label}: {name}')


def parse_case(case, capability):
    _require(isinstance(case, dict) and _FIELDS <= case.keys() <= _FIELDS | {'read_inputs'},
             'missing or unexpected case fields')
    _require(case['capability'] == capability and isinstance(case['name'], str) and case['name'].strip(),
             'wrong case identity')
    nenv = case['nenv']
    _require(type(nenv) is int and nenv > 0 and case['source'] is not None, 'invalid batch or source')
    _require(isinstance(case['models'], dict) and callable(case['reference']), 'missing models or reference')
    for key in ('segments', 'outputs', 'read_inputs'):
        _names(case.get(key, ()), key)
    _require(case['segments'] and case['outputs'], 'missing segments or outputs')
    extensions = case['extensions']
    _require(isinstance(extensions, (tuple, list)) and extensions
             and all(isinstance(item, step_extension.StepExtension) for item in extensions), 'invalid extensions')
    _names([item.binding.segment for item in extensions], 'extension segments')
    specs = [spec for item in extensions for spec in item.state]
    _names([spec.name for spec in specs], 'state')
    initial = case['initial']
    _batch(initial, nenv, 'initial')
    _require(initial.keys() == {spec.name for spec in specs}, 'incomplete initial state')
    for spec in specs:
        dtype = {'real': np.float32, 'int': np.int32, 'bool': np.bool_}.get(spec.kind)
        _require(dtype is not None and initial[spec.name].dtype == dtype, f'initial dtype: {spec.name}')
    _batch(case['inputs'], nenv, 'inputs', np.float32)
    _require(case['inputs'].keys() <= _WRITABLE and (initial or case['inputs']), 'invalid initial inputs')
    frames = case['frames']
    _require(isinstance(frames, (list, tuple)) and frames, 'missing frames')
    for frame in frames:
        _batch(frame, nenv, 'frame', np.float32)
        _require(frame.keys() <= _DRIVES, 'frame may only write external inputs')
    return deepcopy(case)


def load_cases(capability, case_module=None, seed=0):
    module = import_module(resolve_case_module(capability, case_module))
    factory = getattr(module, 'cases', None)
    _require(callable(factory), 'missing cases factory')
    cases = [parse_case(case, capability) for case in factory(capability, seed)]
    _require(cases and len({case['name'] for case in cases}) == len(cases), 'empty or duplicate cases')
    return cases


def _snapshot(sim, fields, state):
    public = fields - state.keys()
    values = sim.read(*sorted(public)) if public else {}
    extra = step_extension.read_state(sim)
    _require(values.keys() == public and extra.keys() == state.keys(), 'incomplete public readback')
    return {name: value.copy() for name, value in (values | extra).items()}


def _unchanged(entry, expected):
    for name, value in expected.items():
        actual = entry[name]
        _require(actual.shape == value.shape and actual.dtype == value.dtype and actual.tobytes() == value.tobytes(),
                 f'unexpected state change: {name}')


def _reference(case, entry):
    expected, rules = case['reference'](deepcopy(entry))
    _batch(expected, case['nenv'], 'reference')
    _require(isinstance(rules, dict) and expected.keys() == rules.keys() == set(case['outputs']),
             'incomplete comparison declaration')
    for rule in rules.values():
        _require(isinstance(rule, dict) and rule.get('kind') in _RULES, 'invalid comparison rule')
    return expected, rules


def run_sequence(case, *, make_sim, measure, compare, levels='3,4'):
    """Use a fresh caller-supplied Sim factory per phase; never select a fallback device.

    make_sim(source, nenv=..., dtype=...) binds the device. measure and compare
    have the signatures of the extension case runner. Only measured frames are returned.
    """
    case = parse_case(case, case['capability'])
    requested = levels.split(',')
    _require(set(requested) <= {'3', '4'} and len(set(requested)) == len(requested), 'invalid levels')
    nenv, initial = case['nenv'], case['initial']
    fields = set(case['outputs']) | set(case.get('read_inputs', ())) | case['inputs'].keys() | {'time'}
    fields.update(name for frame in case['frames'] for name in frame)
    seen, results = [], {}
    baseline = None
    for level in ('warmup', *requested):
        sim = make_sim(case['source'], nenv=nenv, dtype=np.float32)
        _require(all(previous() is not sim for previous in seen), 'reused simulation across phases')
        seen.append(ref(sim))
        sim.write(**deepcopy(case['inputs']))
        step_extension.enable(sim, *case['extensions'], **deepcopy(initial))
        previous = _snapshot(sim, fields, initial)
        if baseline is None:
            _unchanged(previous, case['inputs'] | initial)
            baseline = previous
        else:
            _unchanged(previous, baseline)
        for frame in case['frames']:
            if frame:
                sim.write(**deepcopy(frame))
            entry = _snapshot(sim, fields, initial)
            _unchanged(entry, previous | frame)
            if level == 'warmup':
                sim.step(1)
                break
            expected, rules = _reference(case, entry)
            sample = measure(sim, nenv, case['segments'])
            previous = _snapshot(sim, fields, initial)
            actual = {name: previous[name] for name in case['outputs']}
            checks = compare(actual, expected, rules, nenv)
            results.setdefault(level, []).append(dict(sample=sample, checks=checks))
    return results
