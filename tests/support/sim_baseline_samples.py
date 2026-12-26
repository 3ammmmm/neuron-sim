"""Independent whole-step wall-clock samples on the NKI simulator, not hardware."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns

import numpy as np

from neuron_sim.sim import Sim


@dataclass(frozen=True)
class Sample:
    init_ns: int
    warmup_ns: int | None = None
    advance_ns: int | None = None
    read_ns: int | None = None
    failed_phase: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class Baseline:
    batch_sizes: tuple[int, ...]
    warmup: int
    steps: int
    samples: tuple[Sample, ...]

    def summary(self):
        """Count complete repetitions only; one physical step advances all batches."""
        durations = [sample.advance_ns for sample in self.samples if sample.failed_phase is None]
        total = sum(durations)
        physical_steps = len(durations) * self.steps
        nenv = sum(self.batch_sizes)
        env_steps = nenv * physical_steps
        return dict(
            device='sim', execution='simulator', batches=len(self.batch_sizes), nenv=nenv,
            repeats=len(self.samples), successful=len(durations), failed=len(self.samples) - len(durations),
            physical_steps=physical_steps, batch_steps=len(self.batch_sizes) * physical_steps,
            env_steps=env_steps, samples_ns=durations, total_ns=total,
            min_ns=min(durations, default=None), max_ns=max(durations, default=None),
            median_ns=median(durations) if durations else None,
            mean_ns=total / len(durations) if durations else None,
            env_steps_per_second=env_steps * 1e9 / total if total else None,
        )


def _sample(source, sizes, warmup, steps, clock):
    timings = {}
    sims = []
    for phase in ('init', 'warmup', 'advance', 'read'):
        if phase == 'warmup' and not warmup:
            timings['warmup_ns'] = 0
            continue
        start = clock()
        try:
            if phase == 'init':
                sims = [Sim(source, nenv=size, device='sim', dtype=np.float32) for size in sizes]
            elif phase == 'read':
                for sim in sims:
                    sim.read('time', 'qpos', 'qvel')
            else:
                for sim in sims:
                    sim.step(warmup if phase == 'warmup' else steps)
        except Exception as exc:
            timings[phase + '_ns'] = clock() - start
            return Sample(**timings, failed_phase=phase, error=f'{type(exc).__name__}: {exc}')
        timings[phase + '_ns'] = clock() - start
    return Sample(**timings)


def sample_baseline(source, *, nenv, batch_width=128, warmup=1, steps=1, repeats=1, clock=perf_counter_ns):
    """Run fresh Sim batches per repeat. Width bounds host batches, not internal kernel tiles.

    The clock returns monotonic nanoseconds. A failed phase retains elapsed time;
    unattempted phases are None and the next repeat starts from scratch.
    """
    for name, value in dict(nenv=nenv, batch_width=batch_width, warmup=warmup, steps=steps, repeats=repeats).items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f'{name} must be an integer')
        if value < (0 if name == 'warmup' else 1):
            raise ValueError(f'invalid {name}: {value}')
    sizes = tuple(min(batch_width, nenv - offset) for offset in range(0, nenv, batch_width))
    samples = tuple(_sample(source, sizes, warmup, steps, clock) for _ in range(repeats))
    return Baseline(sizes, warmup, steps, samples)
