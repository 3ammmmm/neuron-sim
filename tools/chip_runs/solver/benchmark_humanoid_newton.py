"""Benchmark: the humanoid Newton step; stdout is simulator-only JSON.

Built on internal APIs and ``tests/support``. Run it from the repository root:
``python -m tools.chip_runs.solver.benchmark_humanoid_newton``.
"""

import copy
import json
from collections import Counter
from copy import copy as _copy
from dataclasses import dataclass
from numbers import Integral
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, loader, plan
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.contact.core.contact_assemble.static import BINDING as CONTACT
from tests.support.mujoco_reference import metrics, mjref, runner, segments
from neuron_sim import ops
from neuron_sim.runtime.plan import Plan, forward_steps

SOLVER = 'newton_islands'
EULER = 'integrate_euler'
PHASES = ('first', 'warmup', 'measure', 'measure')


def execution(schedule, dispatch, accounting):
    checked = verify_execution(schedule, dispatch, 1)
    if not checked.accepted:
        raise ValueError(checked.reasons)
    names = [step['segment'] for step in dispatch['steps']]
    _route(names, True)
    segments = accounting['segments']
    if set(names) != set(segments) or accounting['device_segments'] != len(names) or accounting['host_segments']:
        raise ValueError('incomplete simulator accounting')
    for step in dispatch['steps']:
        entry = segments[step['segment']]
        if (entry['calls'] != 1 or set(entry['devices']) != {'sim'} or not entry['seconds'] > 0
                or entry['instructions'] != step['instructions'] or not step['instructions']['DMA']):
            raise ValueError(f"invalid accounting for {step['segment']}")
    return dict(segments=names, launches=checked.leaf_launches,
                nested_seconds={name: segments[name]['seconds'] for name in (SOLVER, EULER)},
                solver=dispatch['steps'][names.index(SOLVER)])


def validate(model, initial, layout, fields):
    result = SimpleNamespace(**fields, dtype=np.dtype(np.float32))
    if result.flags.any() or result.overflow_count.any() or not (result.solver_niter > 0).all():
        raise ValueError('invalid or inactive solve')
    state = runner.state_only(model, initial)
    _clock(np.array([state.time], np.float32), result.time, model.opt.timestep, True)
    _score(model, [state], result, True)
    match = _contacts(model, [state], result, 'forward')
    rows = _rows(layout, result, 0, match, state)
    contact_rows = np.asarray(rows)[np.isin(layout.efc_type[rows], mjref.CONTACT_TYPES)]
    active_contacts = np.unique(layout.efc_id[contact_rows])
    if not active_contacts.size or not result.efc_force[0, contact_rows].any():
        raise ValueError('missing active contact or force')
    ordered = dict(fields, efc_force=result.efc_force[:, rows])
    testing.assert_fields(ordered, _stack([state], ('qacc', 'qfrc_constraint', 'efc_force')),
                          'forward', 'humanoid', np.float32)
    return dict(ncon=int(result.ncon[0]), nefc=len(rows), active_contact_slots=active_contacts.tolist(),
                active_geom_pairs=result.contact_geom[0, active_contacts].tolist(),
                active_rows=list(map(int, rows)), solver_niter=int(result.solver_niter[0]),
                final={key: ordered[key][0].tolist() for key in (*FIELDS, 'qacc', 'qfrc_constraint', 'efc_force')})


def summarize(samples, init_ns):
    if tuple(sample['phase'] for sample in samples) != PHASES:
        raise ValueError('wrong first/warmup/measurement boundary')
    previous = init_ns
    for index, sample in enumerate(samples):
        if sample['id'] != index or not previous <= sample['start_ns'] < sample['end_ns']:
            raise ValueError('duplicate or overlapping step')
        previous = sample['end_ns']
    measured = [sample for sample in samples if sample['phase'] == 'measure']
    durations = [sample['end_ns'] - sample['start_ns'] for sample in measured]
    return dict(window_ids=[sample['id'] for sample in measured], env_steps=len(measured),
                elapsed_ns=sum(durations), median_step_ns=median(durations),
                env_steps_per_second=len(measured) * 1e9 / sum(durations),
                nested_seconds={name: sum(sample['nested_seconds'][name] for sample in measured)
                                for name in (SOLVER, EULER)})


def benchmark():
    origin = perf_counter_ns()
    model = make_model('humanoid', np.float32)
    recipe = next(case for case in HUMANOID if case.solver == model.opt.solver)
    trace, _ = record(recipe, np.float32)
    _, initial = trace.restore()
    initial.qacc_warmstart.fill(0)
    inputs = {key: value.astype(np.float32) for key, value in _stack([initial], INPUTS).items()}
    engine = loader.put_model(model)
    layout = make_constraint_layout(engine)
    schedule = plan.build_plan(engine)
    sim = Sim(model, device='sim', nenv=1, dtype=np.float32)
    init_ns = perf_counter_ns() - origin
    samples = []
    for index, phase in enumerate(PHASES):
        sim.reset()
        sim.write(**inputs)
        before = sim.read(*inputs, 'qacc_warmstart')
        for key, value in inputs.items():
            np.testing.assert_array_equal(before[key], value, err_msg=key)
        np.testing.assert_array_equal(before['qacc_warmstart'], 0)
        start = perf_counter_ns() - origin
        sim.step(n=1)
        end = perf_counter_ns() - origin
        checked = execution(schedule, launcher.last_run(), sim.accounting())
        fields = sim.read(*CONTACT.writes, 'geom_xpos', 'geom_xmat', 'efc_active', *SOLVE, *FIELDS)
        outcome = validate(model, initial, layout, fields)
        samples.append(dict(id=index, phase=phase, start_ns=start, end_ns=end, **checked, **outcome))
    return dict(source='sim', model='humanoid', recipe=recipe.label(), dtype='float32', nenv=1, nstep=1,
                operating_point='validation', iterations=model.opt.iterations, tolerance=model.opt.tolerance,
                solver=SOLVER, integrator=EULER, nv=model.nv,
                timestep=model.opt.timestep, initial={key: value[0].tolist() for key, value in before.items()},
                clock='perf_counter_ns relative to initialization; synchronous Sim.step only',
                init_ns=init_ns, samples=samples, summary=summarize(samples, init_ns))


INPUTS = ('qpos', 'qvel', 'act', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'mocap_pos', 'mocap_quat', 'time')
SOLVE = ('qacc', 'efc_force', 'qfrc_constraint', 'solver_niter')
ROUTE = ('contact_assemble', 'constraint_assemble', 'newton_islands', 'check_state', 'integrate_euler')


def _stack(states, fields):
    return {name: np.stack([getattr(state, name) for state in states]) for name in fields}


def _route(names, step):
    assert 'solve_newton' not in names and 'solve_cg' not in names, 'global solver'
    assert tuple(name for name in names if name in ROUTE) == (ROUTE if step else ROUTE[:-1])
    assert names[names.index('acceleration') + 1] == 'newton_islands'


def _clock(start, actual, timestep, step):
    expected = start + start.dtype.type(timestep) if step else start
    np.testing.assert_array_equal(actual, expected, err_msg='wrong time advance')


def _handoff(acceleration, actual):
    np.testing.assert_array_equal(actual, acceleration, err_msg='stale acceleration')


def _contacts(model, sources, result, segment):
    expected = [mjref.contacts(model, source) for source in sources]
    replay = [metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, contacts)
              for source, contacts in zip(sources, expected, strict=True)]
    match = metrics.match_contacts(
        model, expected, vars(result), segment, TABLE.for_model('humanoid'), result.dtype.name, result.dtype,
        params=segment == 'contact_assemble', pointwise=result.dtype == np.float64, replay=replay,
    )
    for report in match.results:
        assert report.ok, (segment, report.line())
    return match


def _rows(layout, result, lane, match, source):
    active = np.flatnonzero(result.efc_active[lane])
    types = layout.efc_type[active]
    owners = [match.slot_to_mj[lane][owner] if kind in mjref.CONTACT_TYPES else owner
              for kind, owner in zip(types, layout.efc_id[active], strict=True)]
    rows = dict(zip(metrics._row_keys(types, owners), active, strict=True))
    keys = metrics._row_keys(source.efc_type, source.efc_id)
    assert set(rows) == set(keys) and len(rows) == source.nefc > 0
    return [rows[key] for key in keys]


def _score(model, states, result, step):
    sources = [c_reference(model, state)[0] for state in states]
    match = _contacts(model, sources, result, 'forward')
    geometry = []
    for lane in range(len(states)):
        frame = mujoco.MjData(model)
        frame.geom_xpos[:] = result.geom_xpos[lane]
        frame.geom_xmat[:] = result.geom_xmat[lane].reshape(frame.geom_xmat.shape)
        mujoco.mj_collision(model, frame)
        geometry.append(frame)
    _contacts(model, geometry, result, 'contact_assemble')
    layout = make_constraint_layout(loader.put_model(model))
    replay = []
    for lane, (state, source) in enumerate(zip(states, sources, strict=True)):
        slots = _rows(layout, result, lane, match, source)
        assert not result.efc_force[lane, ~result.efc_active[lane]].any()
        if result.dtype == np.float32:
            mjref.round_data_f32(source)
        reports = metrics.check_solve(
            model, source, 'solve_newton@validation', TABLE, result.dtype.name, model='humanoid',
            qacc=result.qacc[lane], efc_force=result.efc_force[lane, slots],
            qfrc_constraint=result.qfrc_constraint[lane],
        )
        assert len(reports) == 3
        for report in reports:
            assert report.ok, (lane, report.line())
        if step:
            replay.append(_replay(model, source, result, lane))
            mujoco.mj_step(model, state)
            assert not state.warning.number.any()
    if step:
        _handoff(result.qacc, result.qacc_warmstart)
        testing.assert_fields(vars(result), _stack(replay, FIELDS), 'integrate_euler', 'humanoid', result.dtype)
        testing.assert_fields(vars(result), _stack(states, ('qpos', 'qvel', 'time')), 'step', 'humanoid', result.dtype)
        warmstart = _stack(states, ('qacc_warmstart',))['qacc_warmstart']
        testing.assert_fields({'qacc': result.qacc_warmstart}, {'qacc': warmstart}, 'forward', 'humanoid', result.dtype)


FIELDS = ('qvel', 'qpos', 'time', 'qacc_warmstart')


def _replay(model, source, entry, lane):
    state = _copy(source)
    state.qacc[:] = entry.qacc[lane]
    state.qfrc_constraint[:] = entry.qfrc_constraint[lane]
    mujoco.mj_Euler(model, state)
    assert not state.warning.number.any()
    return state


VALIDATION = segments.OPERATING_POINTS['validation']
TABLE = metrics.Tolerances.load()


def make_model(name='spheres', dtype=np.float64):
    if name != 'spheres':
        model = mjref.load_model(mjref.model_files(name)[0])
    else:
        model = mujoco.MjModel.from_xml_string('''
        <mujoco>
          <option solver="Newton" integrator="Euler"/>
          <worldbody>
            <geom type="plane" size="2 2 .1"/>
            <body name="left">
              <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
              <geom type="sphere" size=".1" mass="1"/>
            </body>
            <body name="free" pos="0 1 1">
              <joint type="slide" axis="0 0 1"/>
              <geom type="sphere" size=".05" contype="0" conaffinity="0"/>
            </body>
            <body name="right">
              <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
              <geom type="sphere" size=".1" mass="2"/>
            </body>
          </worldbody>
        </mujoco>''')
    model = mjref.with_options(model, VALIDATION)
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
    assert not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ISLAND
    return mjref.round_model_f32(model) if dtype == np.float32 else model


def c_reference(model, state, dtype=np.float64):
    """Return an unsolved C assembly and its independently solved copy."""
    source = runner.state_only(model, state)
    mujoco.mj_fwdPosition(model, source)
    mujoco.mj_fwdVelocity(model, source)
    mujoco.mj_fwdActuation(model, source)
    mujoco.mj_fwdAcceleration(model, source)
    if dtype == np.float32:
        mjref.round_data_f32(source)
    solved = copy.copy(source)
    mujoco.mj_fwdConstraint(model, solved)
    assert not solved.warning.number.any()
    return source, solved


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


HUMANOID = tuple(recipe for recipe in CASES if recipe.xml == 'humanoid/humanoid.xml')
INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class TraceInput:
    recipe: Recipe
    state: np.ndarray

    def restore(self):
        model = testing.model(self.recipe.xml)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        model.opt.solver = self.recipe.solver
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, self.state.astype(np.float64, copy=False), INTEGRATION)
        mujoco.mj_fwdPosition(model, data)
        return model, data


@dataclass(frozen=True)
class Step:
    number: int
    fields: dict


@dataclass(frozen=True)
class Reference:
    active_geom_pairs: tuple
    nefc: int
    steps: tuple[Step, ...]


def record(recipe, dtype=np.float64):
    model, data = rebuild(recipe)
    state = np.empty(mujoco.mj_stateSize(model, INTEGRATION))
    mujoco.mj_getState(model, data, state, INTEGRATION)
    if dtype == np.float32:
        state = state.astype(dtype)
        mujoco.mj_setState(model, data, state.astype(np.float64), INTEGRATION)
        mujoco.mj_fwdPosition(model, data)
    active = data.contact.geom[data.contact.efc_address >= 0]
    pairs = tuple(map(tuple, active.tolist()))
    nefc = data.nefc
    steps = []
    for number in (recipe.warmup + 1, recipe.warmup + 2):
        mujoco.mj_step(model, data)
        assert not data.warning.number.any(), (recipe.label(), number, data.warning.number)
        steps.append(Step(number, {'qpos': data.qpos.copy(), 'qvel': data.qvel.copy(), 'time': data.time}))
    return TraceInput(recipe, state), Reference(pairs, nefc, tuple(steps))


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
