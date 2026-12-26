"""Read-only serial budget: python -m tools.suite_duration_budget plan.json history.json --minutes 90

Both JSON arrays contain {process, nodes: [pytest nodeid, ...]}. History adds
start, end (seconds on a common clock) and returncode. Null end or returncode
means interrupted. Optional passed lists final passing nodes if available.
Latest start wins per process; never splice attempts or prorate changed groups.
Completeness describes timing coverage, not proof of chip execution or test success.
"""

import argparse
import json
import math
from pathlib import Path


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('expected finite nonnegative time')
    return value


def budget_status(known_seconds, limit_seconds, *, complete):
    """Compare a serial subtotal or a whole-suite measurement to an inclusive cap."""
    if _number(known_seconds) > _number(limit_seconds):
        return 'over'
    return 'fits' if complete else 'unknown'


def _identifier(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError('expected a nonempty identifier')
    return value


def _nodes(values):
    if not isinstance(values, list):
        raise ValueError('expected a node list')
    nodes = {_identifier(node) for node in values}
    if len(nodes) != len(values):
        raise ValueError('duplicate node')
    return nodes


def _attempt(record, expected):
    start = _number(record['start'])
    end = record['end']
    if end is not None and _number(end) < start:
        raise ValueError('end before start')
    code = record['returncode']
    if code is not None and type(code) is not int:
        raise ValueError('invalid returncode')
    collected = _nodes(record['nodes'])
    issues = []
    if end is None or code is None:
        issues.append('interrupted')
    if code not in (0, None):
        issues.append('failed')
    for flag in ('timed_out', 'collection_failed'):
        if type(record.get(flag, False)) is not bool:
            raise ValueError(f'invalid {flag}')
        if record.get(flag):
            issues.append(flag)
    if collected != expected:
        issues.append('changed_nodes')
    passed = _nodes(record['passed']) if 'passed' in record else None
    if passed is not None and passed != collected:
        issues.append('incomplete_results')
    return dict(start=start, end=end, returncode=code, issues=issues,
                not_passed=None if passed is None else sorted(collected - passed),
                missing_nodes=sorted(expected - collected), extra_nodes=sorted(collected - expected))


def suite_duration(plan, history, limit_seconds):
    """Use manifest order for the forecast, not log order or gaps between runs."""
    if not isinstance(plan, list) or not plan or not isinstance(history, list):
        raise ValueError('expected nonempty plan and history array (possibly empty)')
    groups = {}
    owners = set()
    for item in plan:
        name = _identifier(item['process'])
        nodes = _nodes(item['nodes'])
        if name in groups or not nodes or owners & nodes:
            raise ValueError('duplicate process, empty group or duplicate node ownership')
        groups[name] = nodes
        owners.update(nodes)

    attempts = {name: {} for name in groups}
    for record in history:
        name = _identifier(record['process'])
        if name not in groups:
            raise ValueError(f'unplanned process: {name}')
        attempt = _attempt(record, groups[name])
        if attempt['start'] in attempts[name]:
            raise ValueError(f'ambiguous attempt: {name}')
        attempts[name][attempt['start']] = attempt

    limit_seconds = _number(limit_seconds)
    known = 0
    missing = []
    slowest = first = crossing = None
    rows = []
    for name, records in attempts.items():
        ordered = [records[start] for start in sorted(records)]
        latest = ordered[-1] if ordered else None
        seconds = None
        if not latest or latest['issues']:
            missing.append(name)
            if first is None:
                first = name
        else:
            seconds = latest['end'] - latest['start']
            known += seconds
            if slowest is None or seconds > slowest['seconds']:
                slowest = dict(process=name, seconds=seconds)
            if known > limit_seconds and crossing is None:
                crossing = name
                if first is None:
                    first = name
        rows.append(dict(process=name, seconds=seconds, retries=max(0, len(ordered) - 1), attempts=ordered,
                         missing_nodes=latest['missing_nodes'] if latest else sorted(groups[name])))
    return dict(known_seconds=known, limit_seconds=limit_seconds, complete=not missing, missing=missing,
                budget=budget_status(known, limit_seconds, complete=not missing), slowest=slowest,
                first_possible_timeout=first, known_crossing=crossing, processes=rows)


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('duplicate JSON field')
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('history', type=Path)
    parser.add_argument('--minutes', required=True, type=float)
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(), object_pairs_hook=_unique_fields)
        history = json.loads(args.history.read_text(), object_pairs_hook=_unique_fields)
        report = suite_duration(plan, history, args.minutes * 60)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
