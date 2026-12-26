"""Logical Data dependencies within one plan, not physical SBUF lifetimes.

Indices refer to flattened events. A boundary i is before event i, with len(events)
denoting the end. Reuse concerns a workspace copy only: observable Data outputs
must still be preserved separately. No within-event ordering of tiles is inferred.
"""

import argparse
import json
from dataclasses import asdict, dataclass, field

from neuron_sim import ops
from neuron_sim.runtime.plan import Plan, build_plan, forward_steps
from neuron_sim.runtime.conv import Kernel, Schedule
from neuron_sim.types import Binding


@dataclass(frozen=True)
class Event:
    plan_index: int
    path: tuple[str, ...]
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    unknown: str | None = None
    kind: str = 'segment'


@dataclass
class Version:
    name: str
    number: int
    producer: int | None
    consumers: list[int] = field(default_factory=list)
    overwritten_at: int | None = None
    unknown_at: int | None = None

    @property
    def last_read(self):
        return self.consumers[-1] if self.consumers and self.unknown_at is None else None

    @property
    def reuse_from(self):
        if self.unknown_at is not None:
            return None
        return 1 + (self.consumers[-1] if self.consumers else self.producer)


@dataclass
class Report:
    events: list[Event]
    aliases: dict[str, str]
    versions: dict[tuple[str, int], Version]

    def version(self, name, number):
        return self.versions[self.aliases.get(name, name), number]

    def check_reuse(self, name, number, before):
        """Check a proposed workspace release, not storage size or layout compatibility."""
        if not 0 <= before <= len(self.events):
            raise ValueError('boundary outside plan')
        version = self.versions.get((self.aliases.get(name, name), number))
        if version is None or version.reuse_from is None:
            return 'unknown'
        return 'too_early' if before < version.reuse_from else 'after_last_use'

    def to_dict(self):
        return {
            'scope': 'logical workspace only; preserve Data outputs separately',
            'events': [asdict(event) for event in self.events],
            'aliases': self.aliases,
            'versions': [dict(asdict(item), last_read=item.last_read, reuse_from=item.reuse_from)
                         for item in self.versions.values()],
        }


def _binding(name):
    try:
        return getattr(ops.locate(name, 'kernel'), 'BINDING', None)
    except ops.MissingOperator as error:
        if not error.concerns(name, 'kernel'):
            raise
        return None


def _segment(index, path, resolve):
    name = path[-1]
    if name in path[:-1]:
        raise ValueError(f'recursive schedule: {path}')
    binding = resolve(name)
    if isinstance(binding, Schedule):
        for child in binding.steps:
            yield from _segment(index, (*path, child), resolve)
    elif (isinstance(binding, Binding | Kernel) and binding.segment == name
          and all(isinstance(names, tuple) and all(isinstance(key, str) and key for key in names)
                  for names in (binding.reads, binding.writes))):
        yield Event(index, path, binding.reads, binding.writes)
    else:
        yield Event(index, path, (), (), 'missing or mismatched binding')


def _events(plan, resolve):
    for index, step in enumerate(plan.steps):
        path = (step.name,)
        if step.kind == 'segment':
            yield from _segment(index, path, resolve)
        elif step.kind == 'copy':
            destination, source = (name.strip() for name in step.name.split('<-'))
            yield Event(index, path, (source,), (destination,), kind=step.kind)
        elif step.kind == 'zero':
            yield Event(index, path, (), (step.name,), kind=step.kind)
        else:
            yield Event(index, path, (), (), 'unknown step kind', step.kind)


def _canonical(aliases):
    result = {}
    for name in aliases:
        target = name
        seen = set()
        while target in aliases:
            if target in seen:
                raise ValueError(f'alias cycle at {target}')
            seen.add(target)
            target = aliases[target]
        result[name] = target
    return result


def analyze(plan: Plan, *, bindings=None, aliases=None) -> Report:
    """Use kernel BINDINGs or an explicit mapping of Binding/Kernel/Schedule.

    Only a supplied Schedule expands; Binding.calls is not a dispatch trace.
    Aliases are permanent whole-field synonyms, not copies or proposed slot reuse.
    Version 0 is a live-in; writes start at 1. An opaque event may read or
    replace any current value, so subsequent unbound inputs have unknown origin.
    """
    resolve = _binding if bindings is None else bindings.get
    events = list(_events(plan, resolve))
    roots = _canonical(aliases or {})
    report = Report(events, roots, {})
    current = {}
    numbers = {}
    barrier = None

    def fields(names):
        return dict.fromkeys(roots.get(name, name) for name in names)

    for index, event in enumerate(events):
        if event.unknown:
            barrier = index
            for version in current.values():
                version.unknown_at = index
            current.clear()
            continue
        for name in fields(event.reads):
            if name not in current:
                number = numbers.get(name, -1) + 1
                numbers[name] = number
                current[name] = Version(name, number, None, unknown_at=barrier)
                report.versions[name, number] = current[name]
            current[name].consumers.append(index)
        for name in fields(event.writes):
            if name in current:
                current[name].overwritten_at = index
            number = numbers.get(name, 0) + 1
            numbers[name] = number
            current[name] = Version(name, number, index)
            report.versions[name, number] = current[name]
    return report


def main():
    from neuron_sim.runtime import loader
    from tests.support import fixtures as testing

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='public model name or XML path')
    parser.add_argument('--forward-only', action='store_true')
    args = parser.parse_args()
    plan = build_plan(loader.put_model(testing.model(args.model)))
    if args.forward_only:
        plan = Plan(forward_steps(plan))
    print(json.dumps(analyze(plan).to_dict(), indent=2))


if __name__ == '__main__':
    main()
