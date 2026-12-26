"""Benchmark: the box-stack conjugate-gradient step.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.solver.benchmark_boxstack_cg > result.json``.
"""

import json
from collections import Counter
from copy import copy
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter_ns
from types import SimpleNamespace

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, plan
from tests.support import fixtures as testing
from neuron_sim.sim import Sim
from tests.support.sim_baseline_samples import Baseline, Sample
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.support.mujoco_reference import metrics, mjref, runner, segments
from neuron_sim import ops
from neuron_sim.runtime.plan import Plan, forward_steps


TOLS = metrics.Tolerances.load()
EULER = segments.get('integrate_euler')


def _reference(chain, lane, start):
    mjm, rows = chain.mjm, chain.rows
    ref, = testing.staged(mjm, [start], 'mj_fwdPosition')
    records = mjref.contacts(mjm, ref)
    source = metrics.replay32_source(mjm, ref.geom_xpos, ref.geom_xmat, records)
    contacts = {name: getattr(rows, name)[lane:lane + 1] for name in contact_assemble.BINDING.writes}
    match = metrics.match_contacts(mjm, [records], contacts, 'contact_assemble', TOLS.for_model('boxstack'),
                                   rows.dtype.name, rows.dtype, params=True, pointwise=True, replay=[source])
    for report in match.results:
        assert report.ok, report.line()
    if match.replay or match.seed:
        apply_choice(mjm, ref, records, match, source)
        mujoco.mj_projectConstraint(mjm, ref)
    mujoco.mj_fwdVelocity(mjm, ref)
    mujoco.mj_fwdActuation(mjm, ref)
    mujoco.mj_fwdAcceleration(mjm, ref)
    assert not ref.warning.number.any() and ref.nefc > 0
    layout = make_constraint_layout(chain.model)
    slots = np.full(ref.nefc, -1)
    for slot, index in match.slot_to_mj[0].items():
        contact = ref.contact[index]
        offsets = np.arange(2 * (contact.dim - 1))
        slots[contact.efc_address + offsets] = layout.contact_efc_address[slot] + offsets
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(rows.efc_active[lane]))
    if rows.dtype == np.float32:
        mjref.round_data_f32(ref)
    return ref, slots


def _check_euler(result, references, fields):
    expected = {key: np.stack([getattr(ref, key) for ref in references]) for key in fields}
    testing.assert_fields({key: getattr(result, key) for key in fields}, expected,
                          EULER.name, 'boxstack', result.dtype)


INPUTS = segments.get('step').reads
CONTACTS = tuple(name for name in contact_assemble.BINDING.writes if name.startswith('contact_'))
OUTPUTS = (*EULER.writes, 'qacc', 'qfrc_constraint')
PHASES = ('warmup', 'timed')


def _workload(mjm, initial):
    return dict(model='boxstack', recipe=RECIPE.label(), solver='solve_cg', mode='training',
                iterations=mjm.opt.iterations, tolerance=mjm.opt.tolerance, disableflags=mjm.opt.disableflags,
                integrator='integrate_euler', timestep=mjm.opt.timestep, dtype='float32', nenv=1,
                controls='constant', initial={key: getattr(initial, key).tolist() for key in INPUTS})


def _step(sim, phase):
    begin = perf_counter_ns()
    sim.step()
    end = perf_counter_ns()
    record = launcher.last_run()
    accounting = sim.accounting()
    read = perf_counter_ns()
    data = sim.read(*OUTPUTS, *CONTACTS, 'ncon', 'efc_active', 'efc_force', 'flags', 'overflow_count')
    read_ns = perf_counter_ns() - read
    if data['flags'].any() or data['overflow_count'].any():
        raise ValueError('simulator flags or overflow')
    slots = np.flatnonzero(data['contact_dist'][0] < data['contact_includemargin'][0])
    rows = np.flatnonzero(data['efc_active'][0])
    return dict(phase=phase, begin_ns=begin, end_ns=end, read_ns=read_ns, execution=record,
                segment_calls={name: row['calls'] for name, row in accounting['segments'].items()},
                ncon=int(data['ncon'][0]), contact_slots=slots.tolist(), active_rows=rows.tolist(),
                contacts={key: data[key][0, slots].tolist() for key in CONTACTS},
                efc_force=data['efc_force'][0, rows].tolist(),
                state={key: data[key].tolist() for key in OUTPUTS})


def measure(repeats=2):
    if repeats < 2:
        raise ValueError('need at least two independent windows')
    report = dict(windows=[])
    for index in range(repeats):
        begin = perf_counter_ns()
        mjm, _, _, initial = _inputs(1)
        sim = Sim(mjm, nenv=1, device='sim', dtype=np.float32)
        sim._data = initial
        init_ns = perf_counter_ns() - begin
        workload = _workload(mjm, initial)
        if workload != report.setdefault('workload', workload):
            raise ValueError('initial workload drift')
        frames = [_step(sim, phase) for phase in PHASES]
        report['windows'].append(dict(index=index, init_ns=init_ns, frames=frames))
    report['summary'] = summarize(report)
    return report


def _execution(schedule, frame, iterations):
    record = frame['execution']
    checked = verify_execution(schedule, record, 1)
    if not checked.accepted:
        raise ValueError(checked.reasons)
    steps = record['steps']
    if frame['segment_calls'] != Counter(step['segment'] for step in steps):
        raise ValueError('segment accounting mismatch')
    solve = next(step for step in steps if step['segment'] == 'solve_cg')
    leaves = solve.get('steps', [])
    if ([leaf['kernel'] for leaf in leaves] != ['cg_start'] + ['cg_iteration'] * iterations
            or any(leaf['kernel_module'] != solve['kernel'] for leaf in leaves)):
        raise ValueError('missing or wrong CG launches')


def _restore_frame(initial, frame):
    slots, rows = frame['contact_slots'], frame['active_rows']
    if not slots or not rows or frame['ncon'] != len(slots):
        raise ValueError('inactive contact or constraints')
    fields = {}
    for key in OUTPUTS:
        value = np.asarray(frame['state'][key], dtype=np.float32)
        if value.shape != getattr(initial, key).shape or not np.isfinite(value).all():
            raise ValueError(f'invalid {key}')
        fields[key] = value
    for key in CONTACTS:
        fields[key] = getattr(initial, key).copy()
        fields[key][0, slots] = frame['contacts'][key]
    active = np.flatnonzero(fields['contact_dist'][0] < fields['contact_includemargin'][0])
    if active.tolist() != slots or rows != sorted(set(rows)) or rows[0] < 0:
        raise ValueError('invalid active slots')
    fields['efc_active'] = initial.efc_active.copy()
    fields['efc_active'][0, rows] = True
    fields['efc_force'] = initial.efc_force.copy()
    fields['efc_force'][0, rows] = frame['efc_force']
    if not fields['efc_force'].any() or not fields['qfrc_constraint'].any():
        raise ValueError('no contact force')
    return initial.replace(**fields)


def _physics(mjm, model, before, after, reference, number):
    chain = SimpleNamespace(mjm=mjm, model=model, rows=after)
    local, slots = _reference(chain, 0, before)
    forces = after.efc_force[0, slots]
    reports = metrics.check_solve(mjm, local, 'solve_cg@training', TOLS, 'float32', model='boxstack',
                                  rows=np.arange(local.nefc), qacc=after.qacc[0], efc_force=forces,
                                  qfrc_constraint=after.qfrc_constraint[0])
    if len(reports) != 3 or not all(row.ok for row in reports):
        raise ValueError([row.line() for row in reports])
    _check_euler(after, [replay(mjm, local, after.qacc[0])], EULER.writes)
    np.testing.assert_array_equal(after.qacc_warmstart, after.qacc, strict=True)
    if (reference.warning.number.any() or reference.nefc != len(slots)
            or not np.array_equal(reference.contact.geom, local.contact.geom)):
        raise ValueError('independent C contact trajectory mismatch')
    for key in ('qpos', 'qvel', 'time', 'qacc_warmstart', 'qacc', 'qfrc_constraint', 'efc_force'):
        segment = 'step' if key in ('qpos', 'qvel', 'time') else 'forward'
        field = 'qacc' if key == 'qacc_warmstart' else key
        actual = forces[None] if key == 'efc_force' else getattr(after, key)
        expected = np.array([getattr(reference, field)])
        bounds = TABLE.lookup(segment, field, 'float32', steps=number)
        result = metrics.check_array(key, actual, expected, *bounds, after.dtype)
        if not result.ok:
            raise ValueError(result.line())


def summarize(report):
    """Recheck both frames before admitting the timed interval to statistics."""
    mjm, model, (start,), initial = _inputs(1)
    if report['workload'] != _workload(mjm, initial) or len(report['windows']) < 2:
        raise ValueError('wrong workload or too few windows')
    schedule = plan.build_plan(model)
    reference_model = mjref.with_options(mjm, segments.get('step').ref_opt)
    samples = []
    previous_end = 0
    for index, window in enumerate(report['windows']):
        if window['index'] != index or window['init_ns'] <= 0:
            raise ValueError('invalid window')
        before = runner.state_only(mjm, start)
        reference = runner.state_only(reference_model, start)
        for number, (phase, frame) in enumerate(zip(PHASES, window['frames'], strict=True), 1):
            if frame['phase'] != phase or not previous_end <= frame['begin_ns'] < frame['end_ns']:
                raise ValueError('misplaced phase or overlapping interval')
            previous_end = frame['end_ns']
            _execution(schedule, frame, mjm.opt.iterations)
            after = _restore_frame(initial, frame)
            reference, = testing.staged(reference_model, [reference], 'mj_step')
            _physics(mjm, model, before, after, reference, number)
            for key in EULER.writes:
                setattr(before, key, getattr(after, key)[0])
        warmup, timed = window['frames']
        samples.append(Sample(window['init_ns'], warmup['end_ns'] - warmup['begin_ns'],
                              timed['end_ns'] - timed['begin_ns'], timed['read_ns']))
    return Baseline((1,), 1, 1, tuple(samples)).summary()


def validate(report):
    if report['summary'] != summarize(report):
        raise ValueError('summary does not match timed samples')


@dataclass(frozen=True)
class Recipe:
    xml: str
    solver: mujoco.mjtSolver
    seed: int
    warmup: int

    def label(self):
        return f'{self.xml}-Euler-{self.solver.name}-seed{self.seed}-warmup{self.warmup}'


CASES = tuple(
    Recipe(xml, solver, 19, warmup)
    for xml, warmup in [('boxstack/boxstack.xml', 20), ('humanoid/humanoid.xml', 15)]
    for solver in (mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON)
)


def rebuild(recipe):
    model = testing.model(recipe.xml)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.solver = recipe.solver
    source, = testing.states(model, 1, seed=recipe.seed)
    for _ in range(recipe.warmup):
        mujoco.mj_step(model, source)
    mujoco.mj_fwdPosition(model, source)
    if source.warning.number.any():
        raise ValueError(f'{recipe.label()}: MuJoCo warnings {source.warning.number}')
    if not (source.ncon and source.nefc and (source.contact.efc_address >= 0).any()):
        raise ValueError(f'{recipe.label()}: no active contact (ncon={source.ncon}, nefc={source.nefc})')
    return model, source


RECIPE, =(case for case in CASES if case.xml == 'boxstack/boxstack.xml' and case.solver == mujoco.mjtSolver.mjSOL_CG)
CG = segments.get('solve_cg')
TABLE = metrics.Tolerances.load().for_model('boxstack')


def replay(mjm, source, qacc):
    reference = copy(source)
    reference.qacc[:] = qacc
    mujoco.mj_Euler(mjm, reference)
    assert reference.time == source.time + mjm.opt.timestep
    assert not reference.warning.number.any()
    return reference


def _inputs(count):
    original, source = rebuild(RECIPE)
    mjm = mjref.round_model_f32(mjref.with_options(original, {**CG.opt, **CG.variants['training']}))
    starts = [runner.state_only(mjm, source) for _ in range(count)]
    if count > 1:
        starts[-1].qvel[mjm.body('box1').dofadr[0]] += 1
    for state in starts:
        mjref.round_data_f32(state)
        assert state.ncon == state.nefc == 0
    model = loader.put_model(mjm).cast(np.float32)
    initial = loader.put_data(mjm, starts, model, np.float32)
    assert not initial.efc_active.any() and not initial.M.any() and not initial.qacc_smooth.any()
    return mjm, model, starts, initial


def apply_choice(mjm, state, records, match, replay):
    for _, pair in match.replay:
        other = replay(*pair)
        keep = np.any(records['geom'] != pair, axis=1)
        records = {name: np.concatenate((field[keep], other[name])) for name, field in records.items()}
    if match.replay:
        state.ncon = 0
        for index in range(len(records['dim'])):
            contact = mujoco.MjContact()
            for name in ('geom', 'dim', 'pos', 'frame', 'dist', 'includemargin',
                         'solref', 'solreffriction', 'solimp', 'friction'):
                setattr(contact, name, records[name][index])
            assert mujoco.mj_addContact(mjm, state, contact) == 0
    for _, index, _, frame in match.seed:
        state.contact[index].frame[:] = frame
    if match.replay or match.seed:
        mujoco.mj_makeConstraint(mjm, state)
    mujoco.mj_referenceConstraint(mjm, state)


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


if __name__ == '__main__':
    print(json.dumps(measure(), indent=2, allow_nan=False))
