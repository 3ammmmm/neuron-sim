"""Merge trusted reference results and generic comparisons for one extension case."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from tests.support.frame_scoring import CONTACT, SOLVE
from tests.support.extension_case_runner import compare, require
from tests.support.segment_chip_measure import metrics

MATCH = 'metrics.match_contacts'
SOLVER = 'metrics.check_solve'
GENERIC = 'extension_case_runner.compare'
_FIELDS = {MATCH: set(CONTACT), SOLVER: set(SOLVE)}


@dataclass(frozen=True)
class ComparisonFrame:
    level: str
    frame: int
    actual: dict
    reference: dict
    rules: dict


@dataclass(frozen=True)
class Coverage:
    level: str
    frame: int
    source: str
    fields: tuple[str, ...]


@dataclass(frozen=True)
class SpecialtyResult:
    level: str
    frame: int
    source: str
    result: object
    env: int | None = None


def _index(records, expected, role):
    indexed = {}
    for record in records:
        key = (record.level, record.frame)
        if isinstance(record, SpecialtyResult):
            require(record.env is None or type(record.env) is int, 'invalid environment')
            key += (record.source, record.env)
        require(type(record.frame) is int and key in expected, f'{role}: unexpected {key}')
        require(key not in indexed, f'{role}: duplicate {key}')
        indexed[key] = record
    require(indexed.keys() == expected, f'{role}: missing {expected - indexed.keys()}')
    return indexed


def _details(result):
    detail = result.as_json()
    detail.update(kind=result.kind, got=result.got, want=result.want)
    return {name: str(value) if isinstance(value, float) and not isfinite(value) else value
            for name, value in detail.items()}


def _specialty(score, fields, nenv):
    payload = score.result
    if score.source == MATCH:
        require(isinstance(payload, metrics.ContactMatch) and len(payload.slot_to_mj) == nenv, 'invalid ContactMatch')
        rows = payload.results
    else:
        rows = payload
    require(isinstance(rows, list) and rows, f'{score.source}: missing results')
    seen = set()
    for row in rows:
        require(isinstance(row, metrics.FieldResult) and isinstance(row.ok, (bool, np.bool_)), 'invalid FieldResult')
        require(row.field not in seen, f'duplicate result: {row.field}')
        seen.add(row.field)
    if score.source == SOLVER:
        require({'solve:' + name for name in fields} <= seen <= {'solve:' + name for name in SOLVE},
                'incomplete or invalid solve results')
    else:
        require(seen <= _FIELDS[MATCH] | {'contact_set'}, 'invalid contact results')
        if len(rows) != 1 or rows[0].ok:
            needed = {'contact_set'} | (fields - {'contact_geom', 'contact_dim'})
            if 'contact_dim' in fields:
                needed.update('contact_' + name for name in metrics.CONTACT_PARAM_FIELDS)
            require(needed <= seen, f'missing contact results: {needed - seen}')
    return [_details(row) for row in rows]


def _generic(sample, name, nenv):
    rule = sample.rules[name]
    names = [name]
    if rule['kind'] == 'quotient':
        dependencies = {rule['numerator'], rule['denominator'], name}
        names = [key for key in sample.rules if key in dependencies]
    actual, reference, rules = ({key: values[key] for key in names}
                                for values in (sample.actual, sample.reference, sample.rules))
    try:
        check = compare(actual, reference, rules, nenv)[name]
    except ValueError as error:
        return dict(field=name, ok=False, msg=str(error))
    return dict(field=name, ok=True, **check)


def merge_scores(*, levels, nframe, nenv, outputs, frames, coverage=(), results=()):
    """Require a complete zero-based grid; malformed input raises ValueError.

    Declare each source once per covered (level, frame). Supply one ContactMatch
    per batch, or one check_solve list per environment. Rules explicitly request
    generic checks, including on overlaps; omit rules for specialty-only fields.
    Consumers must gate on report['ok'], not on either column in isolation.
    """
    require(type(nframe) is int and nframe > 0 and type(nenv) is int and nenv > 0, 'invalid grid')
    require(levels and set(levels) <= {'3', '4'} and len(set(levels)) == len(levels), 'invalid levels')
    require(isinstance(outputs, (tuple, list)) and outputs and len(set(outputs)) == len(outputs)
            and all(isinstance(name, str) and name for name in outputs),
            'invalid outputs')
    outputs = set(outputs)
    grid = [(level, frame) for level in levels for frame in range(nframe)]
    samples = _index(frames, set(grid), 'frame')
    plan = {key: {} for key in grid}
    expected = set()
    for item in coverage:
        key = (item.level, item.frame)
        require(type(item.frame) is int and key in plan and item.source in _FIELDS, f'invalid coverage: {item}')
        fields = set(item.fields)
        require(fields and len(fields) == len(item.fields) and fields <= _FIELDS[item.source] & outputs,
                f'invalid fields: {item}')
        require(item.source not in plan[key], f'duplicate coverage: {item}')
        plan[key][item.source] = fields
        for env in range(nenv) if item.source == SOLVER else (None,):
            expected.add((*key, item.source, env))
    scores = _index(results, expected, 'specialty')
    checks = []
    for key in grid:
        sample = samples[key]
        covered = set().union(*plan[key].values())
        require(sample.actual.keys() == outputs and outputs - covered <= sample.rules.keys()
                <= sample.reference.keys() <= outputs, f'{key}: incomplete or unexpected comparison fields')
        context = dict(level=sample.level, frame=sample.frame)
        for name in sample.rules:
            checks.append(dict(**context, source=GENERIC, fields=[name], results=[_generic(sample, name, nenv)]))
        for source, fields in plan[key].items():
            for env in range(nenv) if source == SOLVER else (None,):
                score = scores[*key, source, env]
                check = dict(**context, source=source, fields=sorted(fields), env=env,
                             results=_specialty(score, fields, nenv))
                if source == MATCH:
                    check['replay'] = [(int(index), list(map(int, pair))) for index, pair in score.result.replay]
                checks.append(check)
    failures = [dict(check, results=failed) for check in checks
                if (failed := [row for row in check['results'] if not row['ok']])]
    return dict(ok=not failures, checks=checks, failures=failures)
