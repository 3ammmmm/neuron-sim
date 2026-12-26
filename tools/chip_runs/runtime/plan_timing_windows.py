"""Benchmark helpers: serial whole-plan timings, not chip or throughput measurements.

Built on internal APIs; imported from the repository root as ``tools.chip_runs.runtime.plan_timing_windows``.
"""

from dataclasses import dataclass, replace
from numbers import Integral
from time import monotonic_ns

from neuron_sim.runtime import launcher, plan


@dataclass(frozen=True)
class Window:
    phase: str
    index: int
    start_ns: int
    end_ns: int
    requested: int
    completed: int
    error: str | None = None

    @property
    def elapsed_ns(self):
        return self.end_ns - self.start_ns


@dataclass(frozen=True)
class Measurement:
    model_id: str
    device: str
    nenv: int
    windows: tuple[Window, ...]

    @property
    def steady(self):
        return tuple(window for window in self.windows if window.phase == 'steady' and window.error is None)

    @property
    def status(self):
        last = self.windows[-1]
        if last.error is not None:
            return f'{last.phase}_failed'
        return 'complete' if self.steady else 'no_steady'


class BenchmarkFailure(RuntimeError):
    """The failed attempt and all preceding windows are available in measurement."""

    def __init__(self, measurement):
        self.measurement = measurement
        last = measurement.windows[-1]
        super().__init__(f'{last.phase}[{last.index}]: {last.error}')


def _build(model):
    """Populate the same schedule cache as launcher.run_plan, without advancing state."""
    slots = (tuple(plan.COLLISION_STEPS), tuple(plan.CONSTRAINT_STEPS), tuple(plan.SOLVE_STEPS))
    return model.cache((launcher.__name__, 'plan', slots), lambda: plan.build_plan(model))


def _completed(device, requested):
    record = launcher.last_run()
    execution = {'sim': 'simulator', 'reference': 'reference'}[device]
    if not record or record.get('segment') != 'plan' or record.get('device') != device:
        raise RuntimeError('missing or inconsistent plan completion')
    completed = record.get('nstep')
    if record.get('execution') != execution or type(completed) is not int or completed != requested:
        raise RuntimeError('missing or inconsistent plan completion')
    return completed


def measure_plan(model, data, *, model_id, device, warmup, steady, clock=monotonic_ns):
    """Return (measurement, final Data). Each phase supplies step counts per call.

    Use a fresh model cache per run. The build window covers the static plan;
    lazy segment builds belong to the first warmup. Call windows exclude
    last_run snapshotting. A failed call stops the run and earns no steps.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError('model_id is required')
    if device not in ('sim', 'reference') or data.nenv <= 0:
        raise ValueError('expected sim or reference with positive nenv')
    warmup, steady = tuple(warmup), tuple(steady)
    if steady and not warmup:
        raise ValueError('steady calls require warmup for lazy builds')
    for count in (*warmup, *steady):
        if isinstance(count, bool) or not isinstance(count, Integral) or count <= 0:
            raise ValueError('expected positive integer steps per call')

    nenv = int(data.nenv)
    model = replace(model)
    windows = []

    def snapshot():
        return Measurement(model_id, device, nenv, tuple(windows))

    def tick(previous):
        now = clock()
        if isinstance(now, bool) or not isinstance(now, Integral) or (previous is not None and now < previous):
            raise ValueError('expected nondecreasing integer nanoseconds')
        return int(now)

    for phase, counts in (('build', (0,)), ('warmup', warmup), ('steady', steady)):
        for index, count in enumerate(counts):
            requested = int(count)
            start = tick(windows[-1].end_ns if windows else None)
            try:
                if phase == 'build':
                    _build(model)
                else:
                    data = launcher.run_plan(model, data, device=device, nstep=requested)
            except Exception as error:
                windows.append(Window(phase, index, start, tick(start), requested, 0, repr(error)))
                raise BenchmarkFailure(snapshot()) from error
            end = tick(start)
            try:
                completed = 0 if phase == 'build' else _completed(device, requested)
            except Exception as error:
                windows.append(Window(phase, index, start, end, requested, 0, repr(error)))
                raise BenchmarkFailure(snapshot()) from error
            windows.append(Window(phase, index, start, end, requested, completed))
    return snapshot(), data
