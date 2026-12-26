"""Roll up launcher.last_run() simulator plans, or read one as JSON on stdin.

Paths index successive steps lists from zero. A record is not necessarily a
batch: ordinary kernels already include all batches, LocalPlan records each
launch separately. Never multiply by nstep or use static build declarations.
"""

import json
import sys
from collections import Counter
from collections.abc import Mapping
from numbers import Integral

ENGINES = ('Tensor', 'Vector', 'Scalar', 'GpSimd', 'DMA')


def _counts(values):
    if not isinstance(values, Mapping):
        return None
    result = Counter(dict.fromkeys(ENGINES, 0))
    for engine, count in values.items():
        if engine not in ENGINES or isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError(f'invalid instruction count: {engine!r}={count!r}')
        result[engine] = int(count)
    return result


def _summary(rows):
    known = _counts({})
    missing = 0
    for row in rows:
        if row['instructions'] is None:
            missing += 1
        else:
            known.update(row['instructions'])
    return {'records': len(rows), 'missing': missing, 'known': dict(known),
            'instructions': None if missing or not rows else dict(known)}


def _group(rows, field):
    groups = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return {name: _summary(group) for name, group in groups.items()}


def rollup(record):
    """Return a detached report. Only complete, consistent traces are authoritative.

    An empty instruction map means known zero. A missing record is never
    supplied by a parent's subtotal. Host and empty schedules have no leaves.
    """
    if (not isinstance(record, Mapping) or record.get('segment') != 'plan' or record.get('device') != 'sim'
            or record.get('execution') != 'simulator' or not isinstance(record.get('steps'), (list, tuple))):
        raise ValueError('expected a simulator plan with recorded steps')
    leaves, inactive, issues = [], [], []

    def visit(node, segment, path):
        if not isinstance(node, Mapping) or not isinstance(segment, str) or not segment:
            issues.append({'path': path, 'segment': segment, 'reason': 'missing record or segment'})
            return
        kernel = node.get('kernel')
        identity = {'path': path, 'segment': segment, 'kernel': kernel, 'kernel_module': node.get('kernel_module')}
        execution = node.get('execution', node.get('executed'))
        if execution in ('host', 'not_executed', 'skipped'):
            inactive.append({**identity, 'reason': execution})
            return
        if node.get('device', 'sim') != 'sim' or execution != 'simulator' or node.get('executed') != 'simulator':
            issues.append({**identity, 'reason': 'missing simulator execution record'})
            return
        if 'steps' in node:
            children = node['steps']
            if not isinstance(children, (list, tuple)):
                issues.append({**identity, 'reason': 'missing child records'})
                return
            start = len(leaves)
            for index, child in enumerate(children):
                visit(child, segment, [*path, index])
            parent = _counts(node.get('instructions'))
            subtotal = _summary(leaves[start:])
            if parent is not None and not subtotal['missing'] and parent != subtotal['known']:
                issues.append({**identity, 'reason': 'parent mismatch', 'parent': dict(parent),
                               'children': subtotal['known']})
            elif not children:
                inactive.append({**identity, 'reason': 'empty schedule'})
            return
        if not isinstance(kernel, str) or not kernel:
            issues.append({'path': path, 'segment': segment, 'reason': 'missing kernel'})
            return
        counts = _counts(node.get('instructions'))
        if counts is None:
            issues.append({**identity, 'reason': 'missing instructions'})
        leaves.append({**identity, 'instructions': None if counts is None else dict(counts)})

    for index, step in enumerate(record['steps']):
        visit(step, step.get('segment') if isinstance(step, Mapping) else None, [index])
    totals = _summary(leaves)
    segments = _group(leaves, 'segment')
    if issues:
        totals['instructions'] = None
        for issue in issues:
            segment = issue['segment']
            if isinstance(segment, str) and segment in segments:
                segments[segment]['instructions'] = None
    return {'source': 'simulator', 'nstep': record.get('nstep'), 'complete': not issues,
            'leaves': leaves, 'inactive': inactive, 'issues': issues, 'totals': totals,
            'by_segment': segments, 'by_kernel': _group(leaves, 'kernel')}


if __name__ == '__main__':
    print(json.dumps(rollup(json.load(sys.stdin)), indent=2, allow_nan=False))
