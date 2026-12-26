"""Benchmark: pendula wall time, not chip performance.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.rigid.benchmark_euler_no_contact``.
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from statistics import median
from time import monotonic_ns

import numpy as np

from neuron_sim.runtime import accounting, flags, launcher, layout, loader
from tests.support import fixtures as testing
from neuron_sim.types import DisableBit, IntegratorType
from neuron_sim import ops
from neuron_sim.runtime.plan import Plan, forward_steps
from tools.chip_runs.runtime.plan_timing_windows import Window, _build
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments as seglib
from tests.support.mujoco_reference.metrics import FieldResult

EXECUTION = {'reference': 'reference', 'sim': 'simulator'}


def _case(runner, nenv, seed):
    mjm = testing.model('pendula')
    mjm.opt.integrator = IntegratorType.EULER
    mjm.opt.disableflags |= DisableBit.CONSTRAINT
    sources = testing.states(mjm, min(4, nenv), seed=seed)
    sources.extend(testing.states(mjm, 1, seed=seed + 1 + index)[0] for index in range(nenv - len(sources)))
    reference = testing.staged(mjm, sources, 'mj_step')
    for before, after in zip(sources, reference, strict=True):
        if (after.warning.number.any() or after.ncon or after.nefc
                or after.time != before.time + mjm.opt.timestep):
            raise ValueError('invalid MuJoCo reference step')
    segment = runner.seglib.get('step_smooth')
    return runner.Case(seg=segment, key=segment.name, model='pendula', xml=runner.mjref.model_files('pendula')[0],
                       variant=None, nenv=nenv, seed=seed, group=0, nstep=1, mjm_e=mjm, mjm_r=mjm,
                       inputs=sources, extras={}, expected=[runner.snapshot(segment, mjm, row, None)
                                                          for row in reference])


def _check(results):
    for item in results:
        if not item.ok:
            raise ValueError(item.line())
    return {item.field: float(item.err) for item in results}


def _window(runner, case, model, schedule, device, phase, index):
    data = loader.put_data(case.mjm_e, case.inputs, model, dtype=np.float32)
    digest = hashlib.sha256()
    for name, spec in layout.table(model).items():
        if spec.stage == 'state':
            digest.update(getattr(data, name).tobytes())
    before = data.time.copy()
    recorder = accounting.Recorder()
    previous = launcher._recorder
    launcher.set_recorder(recorder)
    try:
        with runner.mjref.blocked() as calls:
            start = monotonic_ns()
            final = launcher.run_plan(model, data, device=device, nstep=1)
            end = monotonic_ns()
    finally:
        launcher.set_recorder(previous)
    record = launcher.last_run()
    checked = verify_execution(schedule, record, 1, device=device)
    if calls or not checked.accepted:
        raise ValueError(f'invalid execution: {calls} {checked.reasons}')
    report = recorder.report()
    if set(report['devices']) != {device} or report['total_segments'] != len(schedule.steps):
        raise ValueError('inconsistent launch accounting')
    if final.nenv != case.nenv or (final.flags & (1 << flags.bit('BAD_STATE'))).any():
        raise ValueError('invalid final batch')
    if not np.array_equal(final.time, before + np.float32(model.opt.timestep)) or not (final.time > before).all():
        raise ValueError('physical time did not advance by one step')
    delta = final.time.astype(np.float64) - before
    window = Window(phase, index, start, end, 1, checked.completed_steps)
    row = dict(phase=window.phase, index=index, start_ns=start, end_ns=end, elapsed_ns=window.elapsed_ns,
               device=record['device'], execution=record['execution'], requested=window.requested,
               completed=window.completed, env_steps=final.nenv * window.completed, initial_sha256=digest.hexdigest(),
               delta_time_s=[float(delta.min()), float(delta.max())], segments=report['total_segments'],
               kernel_launches=checked.leaf_launches, segment_seconds=report['totals']['seconds'])
    return row, {name: getattr(final, name).copy() for name in case.seg.writes}


def summarize(windows, device, nenv, repeats):
    """Validate the ordered records before crediting just the steady calls."""
    if len(windows) != repeats + 1 or repeats < 1:
        raise ValueError('incorrect window count')
    previous = 0
    for index, row in enumerate(windows):
        expected = ('steady', index - 1) if index else ('warmup', 0)
        if (row['phase'], row['index']) != expected or row['start_ns'] < previous:
            raise ValueError('wrong phase or window order')
        previous = row['end_ns']
        if (row['device'], row['execution']) != (device, EXECUTION[device]):
            raise ValueError('wrong device or execution')
        if (row['requested'], row['completed'], row['env_steps']) != (1, 1, nenv):
            raise ValueError('wrong step count')
        if row['elapsed_ns'] != previous - row['start_ns'] or row['elapsed_ns'] <= 0:
            raise ValueError('invalid duration')
        low, high = row['delta_time_s']
        if not 0 < low <= high < float('inf'):
            raise ValueError('invalid physical time increment')
        if (row['initial_sha256'] != windows[0]['initial_sha256']
                or set(row['vs_mujoco']) != {'qpos', 'qvel', 'act', 'time'}
                or (device == 'sim' and not row.get('vs_reference'))):
            raise ValueError('missing verification or different input')
    samples = [row['elapsed_ns'] for row in windows[1:]]
    total = sum(samples)
    result = dict(samples_ns=samples, median_ns=median(samples), total_ns=total, physical_steps=repeats,
                  env_steps=nenv * repeats, env_steps_per_second=nenv * repeats * 1e9 / total)
    if device == 'sim':
        counts = summarize_sim_steps(SimAttempt(
            batch_id=str(row['index']), attempt=0, nenv=nenv, requested_steps=row['requested'],
            completed_steps=row['completed'], valid_start=0, valid_stop=nenv, segment='step_smooth',
            status='committed', elapsed_ns=row['elapsed_ns'], warmup=row['phase'] == 'warmup') for row in windows)
        if (counts['committed_env_steps'], counts['effective_ns']) != (result['env_steps'], total):
            raise ValueError('inconsistent simulator credit')
        result['padding_slots_excluded'] = counts['padding_slots']
    return result


def _measure(nenv, repeats, seed):
    case = _case(runner, nenv, seed)
    table = runner.metrics.Tolerances.load().for_model(case.model)
    runs = {}
    numpy_ref = []
    for device in EXECUTION:
        model = loader.put_model(case.mjm_e).cast(np.float32)
        start = monotonic_ns()
        schedule = _build(model)
        build_ns = monotonic_ns() - start
        if schedule.steps[-1].name != 'integrate_euler':
            raise ValueError('expected Euler integration')
        windows = []
        for phase, index in [('warmup', 0), *(('steady', number) for number in range(repeats))]:
            row, output = _window(runner, case, model, schedule, device, phase, index)
            row['vs_mujoco'] = _check(runner.compare(case, output, table, 'float32', np.float32))
            if device == 'reference':
                numpy_ref.append(output)
            else:
                if row['initial_sha256'] != runs['reference']['windows'][0]['initial_sha256']:
                    raise ValueError('different device inputs')
                row['vs_reference'] = _check(kernel_vs_reference(case, output, numpy_ref[len(windows)], table))
            windows.append(row)
        runs[device] = dict(plan_build_ns=build_ns, windows=windows,
                            steady=summarize(windows, device, nenv, repeats))
    return dict(nenv=nenv, timestep_s=case.mjm_e.opt.timestep, runs=runs)


def benchmark(widths=(1, 7, 129), repeats=3, seed=19):
    if not widths or any(type(value) is not int or value < 1 for value in (*widths, repeats)):
        raise ValueError('positive widths and repeats required')
    points = [_measure(width, repeats, seed) for width in widths]
    return dict(scope='Host reference and NKI simulator wall time; not chip performance',
                model='pendula', integrator='Euler', constraints=False, dtype='float32', seed=seed, repeats=repeats,
                timing='Fresh plan cache; lazy builds in warmup; each run_plan starts from reloaded inputs.',
                verification='step_smooth all rows; vs_* are passing maximum scaled errors; delta_time_s is [min,max]',
                points=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths', type=int, nargs='+', default=[1, 7, 129])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=19)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(benchmark(args.widths, args.repeats, args.seed), indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')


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


@dataclass(frozen=True, kw_only=True)
class SimAttempt:
    """One execution record. attempt increases within (warmup, batch_id).

    valid_start:valid_stop selects real rows before padding. completed_steps is
    a cumulative prefix, not a delta. Only mark 'committed' after the selected
    rows' physical state has advanced; mere execution success is 'executed'.
    elapsed_ns covers this attempt alone, including any replayed work.
    """

    batch_id: str
    attempt: int
    nenv: int
    requested_steps: int
    completed_steps: int
    valid_start: int
    valid_stop: int
    segment: str
    status: str
    elapsed_ns: int | None
    warmup: bool = False
    group_size: int = 1

    def __post_init__(self):
        counts = (self.attempt, self.nenv, self.requested_steps, self.completed_steps,
                  self.valid_start, self.valid_stop, self.group_size)
        if self.elapsed_ns is not None:
            counts += (self.elapsed_ns,)
        if any(type(value) is not int or value < 0 for value in counts) or not self.group_size:
            raise ValueError('expected nonnegative integer counts and positive group_size')
        if not self.valid_start <= self.valid_stop <= self.nenv or self.completed_steps > self.requested_steps:
            raise ValueError('record exceeds request')
        if not isinstance(self.batch_id, str) or not self.batch_id or type(self.warmup) is not bool:
            raise ValueError('invalid batch identity')
        if not isinstance(self.segment, str) or not self.segment:
            raise ValueError('invalid segment')
        if self.status not in ('committed', 'executed', 'failed'):
            raise ValueError('invalid execution record')


def summarize_sim_steps(records: Iterable[SimAttempt]) -> dict:
    """Count each logical request once. Charge the full time of each advancing attempt.

    Diagnostic times sum known durations. Retry time overlaps the outcome buckets;
    warmup is separate. No rate if any credited attempt lacks positive timing.
    """
    batches = {}
    duplicates = 0
    for record in records:
        attempts = batches.setdefault((record.warmup, record.batch_id), {})
        if record.attempt in attempts:
            if attempts[record.attempt] != record:
                raise ValueError('conflicting attempt record')
            duplicates += 1
        attempts[record.attempt] = record

    requested = committed = padding = warmup_steps = 0
    failures = retries = warmups = 0
    effective_ns = failed_ns = retry_ns = warmup_ns = excluded_ns = 0
    timed = True
    for attempts in batches.values():
        first = attempts[min(attempts)]
        width = first.valid_stop - first.valid_start
        if not first.warmup:
            requested += first.nenv * first.requested_steps
            padding += -first.nenv % (128 * first.group_size)
        prefix = 0
        for index, number in enumerate(sorted(attempts)):
            record = attempts[number]
            if (record.nenv, record.valid_start, record.valid_stop, record.requested_steps, record.group_size) != (
                first.nenv, first.valid_start, first.valid_stop, first.requested_steps, first.group_size
            ):
                raise ValueError('inconsistent batch request')
            elapsed = record.elapsed_ns or 0
            advance = 0
            if record.status == 'committed' and record.segment in ('step', 'step_smooth'):
                advance = width * max(0, record.completed_steps - prefix)
                prefix = max(prefix, record.completed_steps)
            if record.warmup:
                warmups += 1
                warmup_steps += advance
                warmup_ns += elapsed
                continue
            if index:
                retries += 1
                retry_ns += elapsed
            if record.status == 'failed':
                failures += 1
                failed_ns += elapsed
            elif advance:
                committed += advance
                effective_ns += elapsed
                timed &= elapsed > 0
            else:
                excluded_ns += elapsed

    return dict(device='sim', requested_env_steps=requested, committed_env_steps=committed,
                padding_slots=padding, duplicate_records=duplicates, warmup_attempts=warmups,
                warmup_env_steps=warmup_steps, warmup_ns=warmup_ns, failed_attempts=failures,
                failed_ns=failed_ns, retry_attempts=retries, retry_ns=retry_ns, excluded_ns=excluded_ns,
                effective_ns=effective_ns if timed else None,
                env_steps_per_second=committed * 1_000_000_000 / effective_ns if timed and effective_ns else None)


def direct_fields(seg, cand=False, undeclared=()):
    """The arrays compared slot by slot, kernel against reference.  cand: the segment writes candidate slots only
    (runner.candidate_only) -- its cand_dist, cand_pos, cand_frame instead of the contact slots.  undeclared: fields of
    seg.declared_only the engine's BINDING does not write (runner.undeclared_writes), not compared."""
    out = [f for f in seg.writes if f not in undeclared]
    if seg.contact:
        out += list(runner.CAND_FIELDS) if cand else ["contact_" + f for f in metrics.CONTACT_GEOM_FIELDS]
    if seg.rows:
        out += ["efc_" + f for f in seg.row_fields]
    return out


def kernel_vs_reference(case, got_k, got_t, tols, level="kernel"):
    """Same layout on both sides, so every output array is compared slot by slot."""
    tols = runner.case_tolerances(case, tols, level).for_model(case.model)
    res = []
    for f in direct_fields(case.seg, case.cand_only, case.undeclared):
        a, b = got_k.get(f), got_t.get(f)
        if a is None or b is None:
            res.append(FieldResult(f"kernel_vs_reference:{f}", False, kind="structure",
                                   msg=f"get_data of the {'kernel' if a is None else 'reference'} has no such field"))
            continue
        if f in seglib.PATH_POINT_FIELDS:   # only the points C wrote (segments.PATH_FIELDS)
            a, b = runner.path_view(case, f, a), runner.path_view(case, f, b)
        a, b = np.asarray(a), np.asarray(b)
        if f in mjref.INT_FIELDS:
            res.append(metrics.check_array(f"kernel_vs_reference:{f}", a, b, 0.0, 0.0, np.float32, exact_int=True))
            continue
        if not np.isfinite(b).all():
            res.append(FieldResult(f"kernel_vs_reference:{f}", False, kind="structure", msg="the reference output contains NaN or Inf"))
            continue
        if case.seg.name in seglib.SOLVE32_SEGMENTS:
            # Solver segments: kernel and reference are two float32 solvers; in another summation order they stop
            # at another iteration and land on another qacc, and the forces of that qacc differ by the constraint
            # stiffness (MuJoCo's own loop in float32, solver32: 22% of the solver cases differ kernel against
            # reference in another order).  Not compared slot by slot; the kernel is assessed by its outcome against
            # MuJoCo (the kernel-against-MuJoCo results, float32 rule with the solve32 widening), like the reference.
            if not np.isfinite(a).all():
                res.append(FieldResult(f"kernel_vs_reference:{f}", False, kind="structure", msg="the kernel output contains NaN or Inf"))
            continue
        floor, tol = tols.lookup(case.key, f, level)
        excused = []
        if f == "wrap_xpos" and a.shape == b.shape:   # both sides float32: twice the tangent-point allowance
            a, excused = runner.tangent_excuse(case, a, b.astype(np.float64), 2 * seglib.TANGENT_Q, floor, tol)
        ball = []
        if f in ("efc_pos", "efc_pos_imp") and case.seg.rows and a.shape == b.shape:
            a, ball = ball_limit_excused(case, got_t, a, b.astype(np.float64), floor, tol)
        res.append(metrics.check_array(f"kernel_vs_reference:{f}", a, b.astype(np.float64) if a.shape == b.shape else b,
                                       floor, tol, np.float32))
        if excused:
            res[-1].msg = runner.tangent_note(excused)
        if ball:
            res[-1].msg = (f"{len(ball)} ball-joint limit distances outside the table but within the angle-rounding "
                           "allowance (segments.BALL_POS_Q, x2 for kernel against reference): "
                           + ", ".join(f"env {e} slot {k}" for e, k in ball[:4]) + (" ..." if len(ball) > 4 else ""))
    if case.seg.contact and level in seglib.BOUNDARY_LEVELS:
        res = boundary_aligned(case, got_k, got_t, tols, level, res)
    return res


def ball_limit_excused(case, got_t, got, want, floor, tol):
    """A ball joint's limit row, kernel against reference: its distance is range - angle, so where the limit is just
    violated the angle's float32 rounding is all that is left (segments.BALL_POS_Q; metrics.efc_pos_allow, the same
    rule against C).  Each such slot may be off by 2 x BALL_POS_Q x eps32 x (1 + angle) on top of the table, the
    angle C's, from the environment's input qpos.
    Returns (got', [(env, slot)] the allowance let pass)."""
    typ, ids = got_t.get("efc_type"), got_t.get("efc_id")
    if typ is None or ids is None:
        return got, []
    nenv, mjm = case.nenv, case.mjm_e
    g = np.asarray(got)
    try:
        typ = np.asarray(typ).astype(np.int64).reshape(nenv, -1)
        ids = np.asarray(ids).astype(np.int64).reshape(nenv, -1)
        g2 = g.astype(np.float64).reshape(nenv, -1)
        w2 = np.asarray(want, dtype=np.float64).reshape(nenv, -1)
    except ValueError:
        return got, []
    if typ.shape != g2.shape:
        return got, []
    ball = int(mjref.mujoco.mjtJoint.mjJNT_BALL)
    allow = np.zeros_like(g2)
    for e, k in np.argwhere(typ == metrics._LIMIT_JOINT_ROW):
        j = int(ids[e, k])
        if not 0 <= j < mjm.njnt or int(mjm.jnt_type[j]) != ball:
            continue
        adr = int(mjm.jnt_qposadr[j])
        ang = float(mjref._ball_angle(np.asarray(case.inputs[e].qpos[adr:adr + 4]), np.float64))
        allow[e, k] = 2.0 * seglib.BALL_POS_Q * metrics.EPS32 * (1.0 + ang)
    if not allow.any():
        return got, []
    with np.errstate(invalid="ignore"):
        dif = g2 - w2
        moved = np.where(np.isfinite(dif) & (allow > 0), w2 + np.sign(dif) * np.maximum(np.abs(dif) - allow, 0.0), g2)
        before = np.abs(dif) / (np.abs(w2) + floor) > tol
        after = np.abs(moved - w2) / (np.abs(w2) + floor) > tol
    used = [(int(e), int(k)) for e, k in np.argwhere(before & ~after & np.isfinite(dif))]
    return moved.reshape(g.shape).astype(g.dtype), used


def _reference_contacts(got_t, nenv):
    """The reference's active contact slots, per environment, in the form match_contacts takes for MuJoCo's lists
    (plus 'slots': which reference slot each one is)."""
    d = np.asarray(got_t["contact_dist"], dtype=np.float64).reshape(nenv, -1)
    n = d.shape[1]
    inc = np.asarray(got_t["contact_includemargin"], dtype=np.float64).reshape(nenv, n)
    pos = np.asarray(got_t["contact_pos"], dtype=np.float64).reshape(nenv, n, 3)
    frame = np.asarray(got_t["contact_frame"], dtype=np.float64).reshape(nenv, n, 9)
    geom = np.asarray(got_t["contact_geom"]).astype(np.int64).reshape(nenv, n, 2)
    dim = np.asarray(got_t["contact_dim"]).astype(np.int64).reshape(nenv, n) if got_t.get("contact_dim") is not None \
        else np.zeros((nenv, n), dtype=np.int64)
    out = []
    for e in range(nenv):
        a = np.flatnonzero(d[e] < inc[e])
        out.append({"dist": d[e, a], "pos": pos[e, a], "frame": frame[e, a], "geom": geom[e, a],
                    "includemargin": inc[e, a], "dim": dim[e, a], "active": np.ones(len(a), dtype=bool), "slots": a})
    return out


def _reference_rows(got_t, ref, nenv, fields):
    """The reference's active constraint rows per environment, as match_rows takes MuJoCo's; a contact row's id is
    turned from the reference's slot into the index of that contact in `ref` (-1 when the slot is not active)."""
    typ = np.asarray(got_t["efc_type"]).astype(np.int64).reshape(nenv, -1)
    ids = np.asarray(got_t["efc_id"]).astype(np.int64).reshape(nenv, -1)
    act = np.asarray(got_t["efc_active"]).astype(bool).reshape(nenv, -1)
    arrs = {f: np.asarray(got_t["efc_" + f], dtype=np.float64) for f in dict.fromkeys(tuple(fields) + ("pos", "margin"))}
    out = []
    for e in range(nenv):
        rows = np.flatnonzero(act[e])
        where = {int(s): k for k, s in enumerate(ref[e]["slots"])}
        rid = [where.get(int(ids[e, r]), -1) if int(typ[e, r]) in mjref.CONTACT_TYPES else int(ids[e, r]) for r in rows]
        x = {"type": typ[e, rows], "id": np.asarray(rid, dtype=np.int64)}
        for f, a in arrs.items():
            x[f] = a[e][rows]
        out.append(x)
    return out


def boundary_aligned(case, got_k, got_t, tols, level, res):
    """The detection-boundary rule between a kernel and its reference (both float32).
    When the slot-by-slot comparison of the contacts fails, the contacts are matched as a set
    instead, every pair one to one (no patch comparison), and a contact one side has and the other lacks is
    excused when it is within the boundary band (metrics.boundary_reason, widened for a float32 reference).  The
    set result replaces the slot-by-slot contact (and, for segments with rows, row) results only when it passes
    AND excused at least one contact: a kernel that merely orders its slots differently is assessed as before.
    A candidate-only segment (case.cand_only): its candidate slots are compared again with only the excused slots
    left out (both sides' own slots: decoded contacts keep the candidate slot numbers).  The shallow-contact frame
    rule (metrics.shallow_frame) counts as an excuse too: a set match that passes only because a shallow contact's
    frame was left out replaces the slot-by-slot result the same way; so does the tangent-seed rule
    (metrics.seed_frame: kernel and reference normals on two sides of mju_makeFrame's |n_y| < 0.5 test, the kernel's
    tangents assessed against the reference's normal with the kernel's seed)."""
    cand = case.cand_only
    names = {"kernel_vs_reference:contact_" + f for f in metrics.CONTACT_GEOM_FIELDS}
    if cand:
        names |= {"kernel_vs_reference:" + f for f in runner.CAND_FIELDS}
    rows = case.seg.rows
    row_names = {"kernel_vs_reference:efc_" + f for f in (case.seg.row_fields if rows else ())}
    if all(r.ok for r in res if r.field in names | row_names):
        return res
    need = ["contact_" + f for f in ("dist", "pos", "frame", "geom", "includemargin")]
    if rows:
        need += ["efc_type", "efc_id", "efc_active"] + ["efc_" + f for f in case.seg.row_fields] + ["efc_pos", "efc_margin"]
    if any(got_t.get(f) is None or got_k.get(f) is None for f in need):
        return res
    mjm, nenv = case.mjm_r, case.nenv
    t = runner.case_tolerances(case, tols, level).for_model(case.model)
    ref = _reference_contacts(got_t, nenv)
    cm = metrics.match_contacts(mjm, ref, got_k, case.key, t, level, np.float32, family=case.seg.contact,
                                pointwise=True, ref32=True)
    new = list(cm.results)
    if rows:
        new += metrics.match_rows(mjm, _reference_rows(got_t, ref, nenv, case.seg.row_fields), ref, got_k, cm,
                                  case.key, t, level, np.float32, family=rows, fields=case.seg.row_fields)
    if not ((cm.boundary or cm.shallow or cm.seed) and all(r.ok for r in new)):
        return res
    for r in new:
        r.field = "kernel_vs_reference:" + r.field
        if r.field == "kernel_vs_reference:contact_set":
            r.msg = "slots do not match one by one; compared as a matched set instead (detection-boundary rule); " + r.msg
    if cand:
        new += _cand_excused(case, got_k, got_t, tols, level, ref, cm.boundary, cm.seed)
    return [r for r in res if r.field not in names | row_names] + new


def _cand_excused(case, got_k, got_t, tols, level, ref, boundary, seed=()):
    """Candidate slots kernel against reference, slot by slot, without the slots the boundary rule excused; a slot under
    the tangent-seed rule (metrics.seed_frame) has its cand_frame compared with the frame that rule chose."""
    skip = set()
    for e, side, i, _ in boundary:
        skip.add((int(e), int(i) if side == "engine" else int(ref[e]["slots"][int(i)])))
    reframe = {(int(e), int(ref[e]["slots"][int(i)])): alt for e, i, _, alt in seed}
    t = runner.case_tolerances(case, tols, level).for_model(case.model)
    out = []
    for f in runner.CAND_FIELDS:
        a = np.array(got_k[f], dtype=np.float64)
        b = np.asarray(got_t[f], dtype=np.float64)
        if a.shape == b.shape:          # a shape error is reported by check_array
            for e, s in skip:
                a[e, s] = b[e, s]
            if f == "cand_frame":
                b = b.copy()
                for (e, s), alt in reframe.items():
                    b[e, s] = alt.reshape(b[e, s].shape)
        floor, tol = t.lookup(case.key, f, level)
        r = metrics.check_array("kernel_vs_reference:" + f, a.astype(np.asarray(got_k[f]).dtype), b, floor, tol, np.float32)
        r.msg = (r.msg + "; " if r.msg else "") + f"{len(skip)} candidate slots excused by the detection-boundary rule are not compared" + (
            f"; tangent-seed rule: {len(reframe)}" if f == "cand_frame" and reframe else "")
        out.append(r)
    return out


if __name__ == '__main__':
    main()
