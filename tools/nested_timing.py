"""Attribute serial, nested launcher calls on one monotonic host clock.

Paths are local to one last_run() snapshot: () is the entire run and each
index selects a zero-based entry in its parent's steps. For a whole step
capture run_plan(nstep=1); a multi-step plan is a run, not a single step.
"""

from collections.abc import Iterable
from dataclasses import dataclass

type Path = tuple[int, ...]


@dataclass(frozen=True)
class Sample:
    """One half-open interval; an open sample is an error, not zero time."""

    path: Path
    start_ns: int
    end_ns: int | None = None


@dataclass(frozen=True)
class Timing:
    name: str
    execution: str
    composite: bool
    inclusive_ns: int | None
    exclusive_ns: int | None


def attribute(record: dict, samples: Iterable[Sample] = ()) -> dict[Path, Timing]:
    """Return per-call host times. None means unmeasured, never estimated.

    Input samples may be unordered. Known boundaries must follow depth-first
    launch order, even across gaps in sampling. Exclusive time requires all
    immediate children, but not their descendants, to have measured spans.
    """
    spans = {}
    for sample in samples:
        path = sample.path
        if not isinstance(path, tuple) or any(type(index) is not int or index < 0 for index in path):
            raise ValueError(f'invalid call path: {path!r}')
        if path in spans:
            raise ValueError(f'duplicate sample for {path}')
        if sample.end_ns is None:
            raise ValueError(f'missing end for {path}')
        start, end = sample.start_ns, sample.end_ns
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError(f'invalid interval for {path}: {sample}')
        spans[path] = sample

    result = {}
    owners = {}
    previous = None

    def boundary(sample, opening):
        nonlocal previous
        when = sample.start_ns if opening else sample.end_ns
        if previous is not None:
            prior, was_opening = previous
            if when < (prior.start_ns if was_opening else prior.end_ns):
                if was_opening or not opening:
                    reason = 'outside parent'
                else:
                    reason = 'wrong order' if sample.end_ns <= prior.start_ns else 'overlap'
                raise ValueError(f'{reason}: {prior} then {sample}')
        previous = sample, opening

    def visit(node, path):
        if id(node) in owners:
            raise ValueError(f'duplicate call record at {owners[id(node)]} and {path}')
        owners[id(node)] = path
        sample = spans.pop(path, None)
        inclusive = exclusive = None
        if sample is not None:
            boundary(sample, opening=True)
            inclusive = exclusive = sample.end_ns - sample.start_ns
        for index, child in enumerate(node.get('steps', ())):
            duration = visit(child, (*path, index))
            exclusive = None if exclusive is None or duration is None else exclusive - duration
        if sample is not None:
            boundary(sample, opening=False)
        name = node.get('segment') or node.get('kernel')
        if not name:
            raise ValueError(f'missing call name at {path}')
        execution = node.get('execution') or node.get('executed', 'unknown')
        result[path] = Timing(name, execution, 'steps' in node, inclusive, exclusive)
        return inclusive

    visit(record, ())
    if spans:
        raise ValueError(f'unknown call path: {next(iter(spans))}')
    return result
