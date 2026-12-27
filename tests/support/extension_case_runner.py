"""Run public Trainium steps and check them against the host reference and the launch accounting."""

import hashlib
import math
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from importlib import import_module
from time import perf_counter
from unittest.mock import patch

import numpy as np

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.runtime import device as _device
from neuron_sim.sim import _WRITABLE, Sim
from tests.support.segment_chip_measure import adapters, kernel_compare, segments

EPS = 16 * float(np.finfo(np.float32).eps)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def ratio(error, bound, name):
    require(np.isfinite(bound).all() and np.all(bound > 0), f'{name}: invalid bound')
    maximum = float(np.max(np.abs(error) / bound))
    require(maximum <= 1, f'{name}: error/bound = {maximum}')
    return maximum


def compare(actual, reference, rules, nenv):
    require(rules and actual.keys() == reference.keys() == rules.keys(), 'incomplete outputs or criteria')
    results, bounds = {}, {}
    for name, rule in rules.items():
        got, want = np.asarray(actual[name]), np.asarray(reference[name])
        require(got.shape == want.shape and got.size and got.shape[0] == nenv, f'{name}: shape')
        require(got.dtype == want.dtype and got.dtype.kind in 'biuf', f'{name}: dtype')
        kind = rule['kind']
        result = results[name] = dict(kind=kind, shape=list(got.shape), dtype=str(got.dtype),
                                      actual_sha256=digest(got), reference_sha256=digest(want))
        if kind == 'exact':
            if 'table' in rule:  # ids compared through a lookup table, e.g. piece geom ids to source geom ids
                table = np.asarray(rule['table'])
                got, want = table[got], table[want]
            require(got.tobytes() == want.tobytes(), f'{name}: bit mismatch')
            result['mismatches'] = 0
            continue
        if kind == 'decision':
            distance, threshold = np.asarray(rule['value'], float), np.asarray(rule['threshold'], float)
            require(distance.shape == got.shape and np.isfinite(distance).all() and np.isfinite(threshold).all(), name)
            near = abs(distance - threshold) < EPS * (abs(threshold) + 1)
            choices = rule['choices']
            require(near.shape == got.shape and len(choices) == 2 and np.isin(got, choices).all()
                    and np.isin(want, choices).all() and np.all(near | (got == want)), f'{name}: decision')
            result['boundary'] = int(near.sum())
            require(100 * result['boundary'] <= got.size, f'{name}: too many boundary points')
            continue
        require(got.dtype == np.float32, f'{name}: expected float32')
        got, want = got.astype(float), want.astype(float)
        finite = np.isfinite(want)
        require(finite.any() and np.array_equal(got[~finite], want[~finite], equal_nan=True), f'{name}: NaN/Inf')
        if kind == 'float':
            # ``unit`` is the absolute floor in the field's own units (default 1). A field that is another float
            # field times an exact scale carries that field's bound times the scale, floor included.
            unit = rule.get('unit', 1.)
            require(type(unit) is float and math.isfinite(unit) and unit > 0, f'{name}: invalid unit')
            bound = EPS * (abs(want) + unit)
        elif kind == 'sum':
            terms = np.asarray(rule['terms'], float)
            rounds = rule['rounds']
            require(terms.shape[1:] == got.shape and len(terms) and type(rounds) is int and rounds > 0, name)
            bound = EPS * rounds * (abs(terms).sum(axis=0) + 1)
        elif kind == 'solve':
            matrix, rhs = np.asarray(rule['matrix'], float), np.asarray(rule['rhs'], float)
            rounds = rule['rounds']
            require(got.ndim == 2 and matrix.shape == (*got.shape, got.shape[1]) and rhs.shape == got.shape
                    and finite.all() and type(rounds) is int and rounds > 0, name)
            cond = np.linalg.cond(matrix, np.inf)
            result['max_condition'] = float(cond.max())
            residual = np.matvec(matrix, got) - rhs
            scale = np.matvec(abs(matrix), abs(got)) + abs(rhs) + 1
            result['residual_ratio'] = ratio(residual, EPS * rounds * scale, name)
            bound = EPS * rounds * cond[:, None] * (abs(want) + 1)
        elif kind == 'quotient':
            num, den = rule['numerator'], rule['denominator']
            require(num in bounds and den in bounds and rules[num]['kind'] == rules[den]['kind'] == 'sum', name)
            divisor = abs(np.asarray(reference[den], float))
            require(np.all(divisor > 0), name)
            bound = (bounds[num] + abs(want) * bounds[den]) / divisor + EPS * (abs(want) + 1)
        else:
            raise ValueError(f'{name}: missing or unsupported criterion {kind}')
        require(bound.shape == got.shape, f'{name}: bound shape')
        bounds[name] = bound
        result['max_ratio'] = ratio(got[finite] - want[finite], bound[finite], name)
    return results


def _launch_batches(step, batches):
    launches = step['launches']
    if 'resident_commits' in step or 'resident_leaves' in step:
        leaves = step.get('resident_leaves')
        commits = step.get('resident_commits')
        require(leaves and commits and len(set(commits)) == len(commits), 'invalid resident declaration')
        expected = [(path, kernel, batch) for path, kernel in leaves for batch in range(len(batches))]
        if batches[-1] < 128:
            expected.extend((f'commit/{name}/0', 'resident_splice', len(batches) - 1) for name in commits)
        require(len(launches) == len(expected), 'incomplete resident batches')
        for event, (path, kernel, batch) in zip(launches, expected, strict=True):
            require(type(event.get('batch')) is int
                    and (event.get('path'), event['kernel'], event['batch']) == (path, kernel, batch),
                    'invalid resident launch')
            yield batches[batch]
    else:
        require(len(launches) % len(batches) == 0, 'incomplete batches')
        for index, event in enumerate(launches):
            batch = index % len(batches)
            first = launches[index - batch]
            require(event['kernel'] == first['kernel'] and event.get('path') == first.get('path')
                    and event.get('batch', batch) == batch, 'invalid launch')
            yield batches[batch]


def check_step(sample, nenv, required):
    plan = sample['plan']
    require(plan['device'] == 'trn' and plan['execution'] == 'chip' and plan['segment'] == 'plan'
            and plan['nstep'] == 1, 'not a chip step')
    recorder, seen = Recorder(), set()
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    for step in plan['steps']:
        require(step['device'] == 'trn' and step['execution'] == step['executed'] == 'chip'
                and step['nenv'] == nenv and step['uploads'] == step['bytes_in'] == 0, 'nonresident step')
        launches = step['launches']
        counts = Counter()
        for event, rows in zip(launches, _launch_batches(step, batches), strict=True):
            kernel = event['kernel']
            require(kernel and event['executed'] == 'chip' and event.get('device', 'trn') == 'trn'
                    and not event.get('simulate_compiled') and event['nenv'] == rows
                    and positive(event['seconds']), 'invalid launch')
            require(0 < event['sbuf_peak'] <= 212984 and sum(event['instructions'].values()) > 0, 'invalid resources')
            counts.update(event['instructions'])
            seen.update((kernel, step['segment']))
            recorder.record(step['segment'], 'trn', event['seconds'], kernel=kernel, nenv=event['nenv'],
                            instructions=event['instructions'], sbuf_peak=event['sbuf_peak'])
        require(step['instructions'] == dict(counts) and step['sbuf_peak'] == max(
            (event['sbuf_peak'] for event in launches), default=0), 'segment resource mismatch')
    report = recorder.report()
    require(seen and required and set(required) <= seen, f'missing chip launches: {set(required) - seen}')
    require(report == sample['accounting'], 'accounting disagrees with launch trace')
    times = sample['execute_seconds']
    require(len(times) == report['total_segments'] and all(map(positive, times))
            and all(inner <= event['seconds'] for inner, event in zip(times, report['launches'], strict=True)),
            'runtime measurement mismatch')
    wall = sample['wall_seconds']
    require(positive(wall) and wall >= report['totals']['seconds'] and sample['env_per_second'] == nenv / wall,
            'inconsistent timing')


def measure(sim, nenv, required):
    _, session = _device._runtime()
    execute = type(session).execute
    times = []

    def observed(runtime, *args, **kwargs):
        start = perf_counter()
        result = execute(runtime, *args, **kwargs)
        times.append(perf_counter() - start)
        return result

    def forbidden(*args, **kwargs):
        raise RuntimeError('runtime transfer or allocation during resident step')

    with ExitStack() as stack:
        stack.enter_context(patch.object(type(session), 'execute', observed))
        for method in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer',
                       'allocate_tensor'):
            stack.enter_context(patch.object(type(session), method, forbidden))
        start = perf_counter()
        sim.step(1)
        wall = perf_counter() - start
    sample = dict(plan=launcher.last_run(), accounting=sim.accounting(), execute_seconds=times,
                  wall_seconds=wall, env_per_second=nenv / wall)
    check_step(sample, nenv, required)
    return sample


def warm_up(case, *, snapshot=None):
    _, session = _device._runtime()
    allocate = type(session).allocate_tensor
    sizes = []

    def observe(runtime, *args, **kwargs):
        tensor = allocate(runtime, *args, **kwargs)
        sizes.append(int(kwargs['size'] if 'size' in kwargs else args[0]))
        return tensor

    with patch.object(type(session), 'allocate_tensor', observe):
        sim = Sim(case['source'], nenv=case['nenv'], dtype=np.float32, device='trn')
        if case.get('extensions'):
            step_extension.enable(sim, *case['extensions'], **case.get('initial', {}))
        sim.write(**case['inputs'])
        if snapshot is not None:
            snapshot.update(sim.read(*_entry_fields(case)))
        if 'frames' in case:
            sim.write(**case['frames'][0])
        sim.step(1)
    require(sizes and min(sizes) > 0, 'missing HBM allocation record')
    return sim, dict(tensors=len(sizes), bytes=sum(sizes))


def _entry_fields(case):
    fields = set(case.get('read_inputs', ())) | case['inputs'].keys() | {'time'}
    fields.update(name for frame in case.get('frames', ()) for name in frame)
    for item in case.get('extensions', ()):
        if isinstance(item, step_extension.StepExtension):
            fields.update(spec.name for spec in item.state)
    fields.update(case.get('initial', {}))
    return sorted(fields)


def registered(name):
    if name in segments.all_public_names():
        return True
    try:
        segments.get(name)
    except kernel_compare.MissingPiece:
        return False
    return True


def run(capability, case_module, levels='3,4', seed=0):
    from tests.support.score_merge import ComparisonFrame, Coverage, SpecialtyResult, merge_scores

    requested = levels.split(',')
    require(set(requested) <= {'3', '4'} and len(set(requested)) == len(requested), 'expected levels 3,4')
    require(capability.strip(), 'invalid capability')
    adapters.need_chip()
    cases = list(import_module(case_module).cases(capability, seed))
    require(cases and len({case['name'] for case in cases}) == len(cases), 'empty or duplicate cases')
    report = dict(capability=capability, case_module=case_module, seed=seed, levels=requested,
                  segment_records={}, project_specific={})
    for case in cases:
        require(case['capability'] == capability and case['name'], 'wrong case identity')
        extensions = case.get('extensions', ())
        require(isinstance(extensions, (tuple, list)) and all(isinstance(item, (step_extension.StepExtension,
                step_extension.RenderChain)) for item in extensions), 'invalid extensions')
        require(not case.get('initial') or extensions, 'initial state without extensions')
        frames = case.get('frames', ({},))
        drives = _WRITABLE - {'qpos', 'qvel', 'act', 'time'}
        for item in extensions:
            specs = item.inputs if isinstance(item, step_extension.RenderChain) else item.state
            drives = drives.union(spec.name for spec in specs)
        require(isinstance(frames, (tuple, list)) and frames and all(
            isinstance(frame, dict) and frame.keys() <= drives for frame in frames), 'invalid frame inputs')
        require(isinstance(case.get('specialty', {}), dict) and
                (callable(case.get('score')) if case.get('specialty') else 'score' not in case),
                'missing specialty declaration or scorer')
        required = case['segments']
        require(isinstance(required, (tuple, list)) and required and all(required), 'missing required segments')
        require(callable(case['reference']) and case['outputs'], 'missing reference or outputs')
        if registered(capability):
            require(capability in required, 'registered capability missing from step')
    for case in cases:
        nenv, inputs, outputs = case['nenv'], case['inputs'], case['outputs']
        require(type(nenv) is int and nenv > 0, 'empty batch')
        require(isinstance(outputs, (list, tuple)) and len(set(outputs)) == len(outputs), 'invalid outputs')
        frames = case.get('frames', ({},))
        specialty = case.get('specialty', {})
        fields = _entry_fields(case)
        sequence = 'frames' in case
        measured, coverage, scores = [], [], []
        record = dict(nenv=nenv, device='trn', required_segments=case['segments'],
                      input_sha256={name: digest(value) for name, value in inputs.items()},
                      levels={})
        report['project_specific'][case['name']] = record
        for level in requested:
            previous = {} if sequence or specialty or case.get('extensions') else None
            sim, allocations = warm_up(case, snapshot=previous)
            record.setdefault('warmup_allocations', allocations)
            sim.reset()
            sim.write(**inputs)
            samples = []
            for index, frame in enumerate(frames):
                sim.write(**frame)
                entry = sim.read(*fields) if previous is not None else inputs
                if previous is not None:
                    for name, value in (previous | frame).items():
                        require(entry[name].tobytes() == value.tobytes(), f'{name}: discontinuous frame {index}')
                reference, rules = case['reference'](deepcopy(entry if sequence else inputs))
                sample = measure(sim, nenv, case['segments'])
                samples.append(sample)
                if sequence:
                    sample['entry_sha256'] = {name: digest(value) for name, value in entry.items()}
                    previous = sim.read(*fields)
                if not specialty:
                    require(set(outputs) == reference.keys() == rules.keys(), 'missing reference or criterion')
                    sample['checks'] = compare(sim.read(*outputs), reference, rules, nenv)
                    continue
                actual = sim.read(*outputs)
                require(all(value.size and value.shape[0] == nenv for value in actual.values()), 'empty output')
                sample['actual_sha256'] = {name: digest(value) for name, value in actual.items()}
                measured.append(ComparisonFrame(level, index, actual, deepcopy(reference), deepcopy(rules)))
                coverage.extend(Coverage(level, index, source, tuple(names)) for source, names in specialty.items())
                for score in case['score'](level=level, frame=index, entry=deepcopy(entry), actual=deepcopy(actual)):
                    require(isinstance(score, SpecialtyResult) and (score.level, score.frame) == (level, index),
                            'invalid specialty result or frame')
                    scores.append(score)
            result = dict(frames=samples) if sequence else samples[0]
            if sequence or specialty or case.get('extensions'):
                result['warmup_allocations'] = allocations
            record['levels'][level] = result
            del sim
        if specialty:
            merged = merge_scores(levels=requested, nframe=len(frames), nenv=nenv, outputs=outputs,
                                  frames=measured, coverage=coverage, results=scores)
            require(merged['ok'], f"failed checks: {merged['failures']}")
            record['scores'] = merged
    return report
