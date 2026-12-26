"""Benchmark helpers: repeatable pendula Sim.step windows on the reference device, not chip timings.

Built on internal APIs and ``tests/support``; imported from the repository root as
``tools.chip_runs.rigid.pendulum_step_samples``.
"""

from collections import Counter
from dataclasses import dataclass, replace
from numbers import Integral
from time import monotonic_ns

import numpy as np

from neuron_sim.runtime import flags, launcher, loader, plan
from tests.support import fixtures as testing
from neuron_sim.sim import Sim
from tools.chip_runs.rigid.benchmark_euler_no_contact import _case, _check
from neuron_sim import ops
from neuron_sim.runtime.plan import Plan, forward_steps
from tools.chip_runs.runtime.plan_timing_windows import Window


@dataclass(frozen=True)
class Request:
    nenv: int
    steps: int
    repeats: int
    warmup: int = 1
    seed: int = 19
    dtype: type = np.float32

    def __post_init__(self):
        if any(type(value) is not int or value <= 0 for value in (self.nenv, self.steps, self.repeats, self.warmup)):
            raise ValueError('positive integer counts required')
        if self.dtype is not np.float32 and self.dtype is not np.float64:
            raise ValueError('expected float32 or float64')


@dataclass(frozen=True)
class Sample:
    model: str
    device: str
    nenv: int
    window: Window
    start_time: np.ndarray
    result: dict
    read_end_ns: int

    @property
    def end_time(self):
        return self.result['time']

    @property
    def finite(self):
        return all(np.isfinite(value).all() for value in self.result.values())


@dataclass(frozen=True)
class Collection:
    load_start_ns: int
    load_end_ns: int
    warmup: Sample
    samples: tuple[Sample, ...]


def _reference(runner, case, count):
    if count == 1:
        return case
    rows = testing.staged(case.mjm_r, case.inputs)
    for _ in range(count):
        rows = testing.staged(case.mjm_r, rows, 'mj_step')
        if any(row.warning.number.any() or row.ncon or row.nefc for row in rows):
            raise ValueError('invalid MuJoCo reference')
    return replace(case, nstep=count, expected=[runner.snapshot(case.seg, case.mjm_r, row, None) for row in rows])


def validate(runner, request, batch):
    """Rebuild independent C endpoints and audit every window against the original request."""
    if (not isinstance(batch.warmup, Sample) or len(batch.samples) != request.repeats
            or not all(isinstance(sample, Sample) for sample in batch.samples)):
        raise ValueError('missing or extra samples')
    previous = batch.load_end_ns
    if (type(batch.load_start_ns) is not int or type(previous) is not int
            or not 0 <= batch.load_start_ns <= previous):
        raise ValueError('invalid load window')
    case = _case(runner, request.nenv, request.seed)
    table = runner.metrics.Tolerances.load().for_model(case.model)
    dtype = request.dtype
    initial = np.array([row.time for row in case.inputs], dtype=dtype)
    references = {}
    for number, sample in enumerate((batch.warmup, *batch.samples)):
        phase, index, count = ('steady', number - 1, request.steps) if number else ('warmup', 0, request.warmup)
        window = sample.window
        if (sample.model, sample.device, sample.nenv, window.phase, window.index) != (
                case.model, 'reference', request.nenv, phase, index):
            raise ValueError('wrong sample identity or phase')
        values = (sample.nenv, window.index, window.requested, window.completed, window.start_ns,
                  window.end_ns, sample.read_end_ns)
        if any(type(value) is not int for value in values) or window.error is not None:
            raise ValueError('invalid sample record')
        if (window.requested, window.completed) != (count, count):
            raise ValueError('incomplete step count')
        if not previous <= window.start_ns < window.end_ns <= sample.read_end_ns:
            raise ValueError('invalid timing window')
        previous = sample.read_end_ns
        if (set(sample.result) != set(case.seg.writes)
                or not all(isinstance(value, np.ndarray) for value in (sample.start_time, *sample.result.values()))
                or not sample.finite):
            raise ValueError('missing or nonfinite result')
        if any(value.dtype != dtype for value in (sample.start_time, *sample.result.values())):
            raise ValueError('wrong state precision')
        expected = initial.copy()
        for _ in range(count):
            expected += dtype(case.mjm_e.opt.timestep)
        if (not np.array_equal(sample.start_time, initial) or not np.array_equal(sample.end_time, expected)
                or not (expected > initial).all()):
            raise ValueError('wrong physical clock')
        if count not in references:
            references[count] = _reference(runner, case, count)
        _check(runner.compare(references[count], sample.result, table, np.dtype(dtype).name, dtype))


def collect(runner, request, *, step=None, clock=monotonic_ns):
    """Supply the reference runner and an unbound step(sim, n) making one public batch call."""
    if step is None:
        step = Sim.step
    case = _case(runner, request.nenv, request.seed)
    fields = (*case.seg.writes, 'ctrl', 'qfrc_applied', 'xfrc_applied', 'mocap_pos', 'mocap_quat')
    initial = {name: np.array([getattr(row, name) for row in case.inputs], dtype=request.dtype) for name in fields}
    load_start = clock()
    sim = Sim(case.mjm_e, nenv=request.nenv, device='reference', dtype=request.dtype)
    load_end = clock()
    schedule = plan.build_plan(loader.put_model(case.mjm_e))

    def measure(phase, index, count):
        sim.reset()
        sim.write(**initial)
        before = sim.read(*fields)
        if any(not np.array_equal(before[name], value) for name, value in initial.items()):
            raise ValueError('initial state not restored')
        with runner.mjref.blocked() as calls:
            start = clock()
            step(sim, count)
            end = clock()
        result = sim.read(*case.seg.writes, 'flags')
        read_end = clock()
        record = verify_execution(schedule, launcher.last_run(), count, device='reference')
        if calls or not record.accepted:
            raise ValueError(f'invalid execution: {calls} {record.reasons}')
        if (result.pop('flags') & (1 << flags.bit('BAD_STATE'))).any():
            raise ValueError('bad state')
        window = Window(phase, index, start, end, count, record.completed_steps)
        return Sample(case.model, 'reference', request.nenv, window, before['time'], result, read_end)

    warmup = measure('warmup', 0, request.warmup)
    samples = tuple(measure('steady', index, request.steps) for index in range(request.repeats))
    batch = Collection(load_start, load_end, warmup, samples)
    validate(runner, request, batch)
    return batch


_EXECUTION = {'sim': 'simulator', 'reference': 'reference', 'trn': 'chip'}


@dataclass(frozen=True)
class Record:
    requested_steps: int
    completed_steps: int
    leaf_launches: int
    reasons: tuple[str, ...]

    @property
    def accepted(self):
        return not self.reasons


def _finished(info):
    return info.get('completed', True) is True and info.get('status', 'completed') == 'completed'


def _launches(info, path, device, reasons):
    execution = _EXECUTION[device]
    if (not isinstance(info, dict) or not _finished(info) or info.get('executed') != execution
            or info.get('execution', execution) != execution or info.get('device', device) != device
            or not isinstance(info.get('kernel'), str) or not info['kernel'].strip()):
        reasons.append(f'{path}: unfinished or invalid launch')
        return 0
    if device == 'sim':
        module = info.get('kernel_module')
        if not isinstance(module, str) or not module.endswith('.kernel'):
            reasons.append(f'{path}: missing simulator module')
            return 0
    key, unexpected = ('steps', 'launches') if device == 'sim' else ('launches', 'steps')
    if unexpected in info:
        reasons.append(f'{path}: unexpected launch format')
        return 0
    if key not in info:
        return 1
    children = info[key]
    if not isinstance(children, list) or not children:
        reasons.append(f'{path}: missing {key}')
        return 0
    return sum(_launches(child, f'{path}.{key}[{index}]', device, reasons)
               for index, child in enumerate(children))


def _dispatch(step, info, path, device, reasons):
    if info.get('device') != device or not _finished(info):
        reasons.append(f'{path}: wrong device or unfinished dispatch')
    if step.kind in ('copy', 'zero') and device != 'trn':
        if (info.get('execution') != 'host' or info.get('kernel', '') is not None
                or any(key in info for key in ('executed', 'steps', 'launches'))):
            reasons.append(f'{path}: invalid host operation')
        return 0
    if info.get('execution') != _EXECUTION[device]:
        reasons.append(f'{path}: wrong execution')
    if device == 'reference':
        if info.get('kernel') != ops.label(step.name, 'reference') or 'steps' in info or 'launches' in info:
            reasons.append(f'{path}: invalid reference dispatch')
        return 0
    module = ops.label(step.name, 'kernel') if step.kind == 'segment' else step.name
    if info.get('kernel') != module or info.get('kernel_module') != module:
        reasons.append(f'{path}: wrong kernel')
    if device == 'trn' and 'launches' not in info:
        reasons.append(f'{path}: missing launches')
        return 0
    return _launches(info, path, device, reasons)


def verify_execution(plan: Plan, record: dict | None, nstep: int, *, device='sim') -> Record:
    """Count consecutive complete schedules, never nested launches, as physical steps."""
    if isinstance(nstep, bool) or not isinstance(nstep, Integral) or nstep < 0:
        raise ValueError('nstep must be a nonnegative integer')
    if device not in _EXECUTION:
        raise ValueError(f'unknown device: {device}')
    nstep = int(nstep)
    steps = plan.steps if nstep else forward_steps(plan)
    integrations = [index for index, step in enumerate(steps) if step.stage == 'integrate']
    if (not steps or any(step.kind not in ('segment', 'copy', 'zero') for step in steps)
            or (nstep and (integrations != [len(steps) - 1] or steps[-1].kind != 'segment'))):
        return Record(nstep, 0, 0, ('invalid or incomplete plan',))
    if not isinstance(record, dict) or not isinstance(record.get('steps'), list):
        return Record(nstep, 0, 0, ('missing plan record or steps',))

    reasons = []
    if (record.get('segment') != 'plan' or record.get('device') != device
            or record.get('execution') != _EXECUTION[device] or not _finished(record)):
        reasons.append('invalid or unfinished plan record')
    if type(record.get('nstep')) is not int or record['nstep'] != nstep:
        reasons.append(f"nstep: requested {nstep}, recorded {record.get('nstep')!r}")

    iterations = max(1, nstep)
    total = len(steps) * iterations
    expected = Counter(step.name for step in steps)
    for name in expected:
        expected[name] *= iterations
    actual = Counter()
    completed = leaves = 0
    prefix_ok = True
    for index, info in enumerate(record['steps']):
        step = steps[index % len(steps)]
        name = info.get('segment') if isinstance(info, dict) else None
        if isinstance(name, str):
            actual[name] += 1
        if name != step.name or index >= total:
            if prefix_ok:
                wanted = step.name if index < total else 'end of plan'
                reasons.append(f'steps[{index}]: expected {wanted}, got {name!r}')
            prefix_ok = False
            continue
        before = len(reasons)
        leaves += _dispatch(step, info, f'steps[{index}] {name}', device, reasons)
        prefix_ok = prefix_ok and len(reasons) == before
        if prefix_ok and step.stage == 'integrate':
            completed += 1

    for name, count in (expected - actual).items():
        reasons.append(f'missing {name} x{count}')
    for name, count in (actual - expected).items():
        problem = 'unexpected repeat' if name in expected else 'unexpected segment'
        reasons.append(f'{problem} {name} x{count}')
    if completed != nstep:
        reasons.append(f'incomplete steps: {completed}/{nstep}')
    return Record(nstep, completed, leaves, tuple(reasons))
