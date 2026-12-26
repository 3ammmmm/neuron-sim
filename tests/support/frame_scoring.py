"""Pair per-environment step snapshots; no device execution."""

from dataclasses import dataclass

import numpy as np

from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments

STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
SOLVE = ('qacc', 'efc_force', 'qfrc_constraint')
CONTACT = tuple('contact_' + name for name in ('dist', 'pos', 'frame', 'geom', 'dim', *metrics.CONTACT_PARAM_FIELDS))


@dataclass(frozen=True)
class FrameKey:
    capability: str
    level: str
    model: str
    env: int
    frame: int


@dataclass(frozen=True)
class Sample:
    key: FrameKey
    values: dict


@dataclass(frozen=True)
class Replay(Sample):
    """Segment reference outputs and the C snapshot from this step's actual input, before constraint solve."""

    source: object


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _index(samples, expected, role):
    result = {}
    for sample in samples:
        key = sample.key
        _require(type(key.env) is int and type(key.frame) is int and key in expected, f'{role}: unexpected {key}')
        _require(key not in result, f'{role}: duplicate {key}')
        result[key] = sample
    _require(result.keys() == expected.keys(), f'{role}: missing {expected.keys() - result.keys()}')
    return result


def _trajectory_row(name):
    if name in ('qpos', 'qvel', 'time', 'act'):
        return 'step', name
    if name == 'qacc_warmstart':
        return 'forward', 'qacc'
    if name in ('qfrc_spring', 'qfrc_damper'):
        return 'forward', 'qfrc_passive'
    if name in segments.get('forward').writes or name == 'efc_force':
        return 'forward', name
    return None


def _compare(table, name, actual, reference, row):
    got, want = np.asarray(actual), np.asarray(reference)
    _require(got.shape == want.shape and want.dtype.kind == 'f' and np.isfinite(want).all(), f'{name}: reference')
    _require(got.dtype == np.float32 and np.isfinite(got).all(), f'{name}: actual')
    floor, tol = table.lookup(*row, 'float32')
    return metrics.check_array(name, got[None], want[None], floor, tol, np.float32)


def _check_entry(mjm, key, entry, source, previous, required):
    _require(getattr(source, 'model', None) is mjm, f'{key}: replay model')
    _require(required <= entry.keys(), f'{key}: missing entry {required - entry.keys()}')
    for name, value in entry.items():
        value = np.asarray(value)
        native = getattr(source, name, None)
        if name in STATE:
            _require(value.dtype == np.float32, f'{key}: entry dtype {name}')
        _require(native is not None and np.isfinite(value).all() and np.array_equal(value, native),
                 f'{key}: replay entry {name}')
        if previous is not None and name in STATE and name in previous:
            _require(np.array_equal(value, previous[name]), f'{key}: discontinuous {name}')


def _contacts(mjm, source, output, table):
    expected = mjref.contacts(mjm, source)
    replay = metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, expected)
    got = {name: np.asarray(output[name])[None] for name in CONTACT}
    for name, value in got.items():
        _require(np.isfinite(value).all(), f'{name}: nonfinite')
        if name in ('contact_geom', 'contact_dim'):
            _require(value.dtype.kind in 'iu', f'{name}: expected integer')
    match = metrics.match_contacts(mjm, [expected], got, 'contact_assemble', table, 'float32', np.float32,
                                   params=True, replay=[replay])
    _require(any(result.field == 'contact_set' for result in match.results), 'incomplete contact comparison')
    return match.results


def _solve(mjm, source, output, table):
    solver = {segments.SOLVER_CG: 'solve_cg', segments.SOLVER_NEWTON: 'solve_newton'}.get(int(mjm.opt.solver))
    _require(solver, 'unsupported solver')
    mode = 'training' if mjm.opt.tolerance == 0 else 'validation'
    values = {name: np.asarray(output[name]) for name in SOLVE}
    for name, value in values.items():
        size = source.nefc if name == 'efc_force' else mjm.nv
        _require(value.shape == (size,) and value.dtype == np.float32, f'{name}: solve exit')
    results = metrics.check_solve(mjm, source, f'{solver}@{mode}', table, 'float32', **values)
    _require({result.field for result in results} == {'solve:' + name for name in SOLVE}, 'incomplete solve')
    return results


def score_frames(*, capability, level, model, mjm, nenv, nframe, fields, entries, outputs, independent, replays,
                 contact=False, solve=False, inputs=()):
    """Score a complete zero-based grid. Each sample omits the batch axis; efc_force is in active C row order.

    fields maps ordinary outputs to their replay segments. solve adds all three post-constraint exits.
    inputs lists additional required step inputs (e.g. applied loads). Continuous independent drift is diagnostic;
    replay and both specialties always gate. Returns FieldResults by frame and comparison path.
    """
    _require(capability.strip() and model.strip() and level in ('3', '4'), 'invalid case')
    _require(all(type(count) is int and count > 0 for count in (nenv, nframe)), 'invalid grid')
    _require(fields or contact or solve, 'empty scoring plan')
    for name, segment in fields.items():
        _require(name not in SOLVE + CONTACT and name in segments.get(segment).writes, f'{name}: wrong exit')
    expected = dict.fromkeys(FrameKey(capability, level, model, env, frame)
                             for frame in range(nframe) for env in range(nenv))
    entries = _index(entries, expected, 'entry')
    outputs = _index(outputs, expected, 'output')
    independent = _index(independent, expected, 'independent')
    replays = _index(replays, expected, 'replay')
    names = tuple(fields) + (SOLVE if solve else ())
    trajectory = {name: _trajectory_row(name) for name in names}
    required = set(STATE) | set(inputs)
    if mjm.nu:
        required.add('ctrl')
    if mjm.na:
        required.add('act')
    table = metrics.Tolerances.load().for_model(model)
    report, previous = {}, {}
    with harness_path():
        for key in expected:
            output, reference, replay = outputs[key].values, independent[key].values, replays[key]
            _require(isinstance(replay, Replay), f'{key}: missing replay source')
            _check_entry(mjm, key, entries[key].values, replay.source, previous.get(key.env), required)
            _require(output.keys() == set(names + (CONTACT if contact else ())), f'{key}: output fields')
            _require(reference.keys() == set(names) and replay.values.keys() == fields.keys(), f'{key}: references')
            checks = report[key] = {'independent': [], 'replay': []}
            for name, row in trajectory.items():
                _require(name == 'efc_force' or np.size(output[name]), f'{key}: empty {name}')
                check = _compare(table, name, output[name], reference[name], row or (fields[name], name))
                checks['independent'].append(check)
            for name, segment in fields.items():
                checks['replay'].append(_compare(table, name, output[name], replay.values[name], (segment, name)))
            if contact:
                checks['contact'] = _contacts(mjm, replay.source, output, table)
            if solve:
                checks['solve'] = _solve(mjm, replay.source, output, table)
            for path, results in checks.items():
                for result in results:
                    if path == 'independent' and (nframe > 1 or trajectory[result.field] is None):
                        continue
                    if not result.ok:
                        raise ValueError(f'{key} {path}: {result.line()}')
            previous[key.env] = output
    return report
