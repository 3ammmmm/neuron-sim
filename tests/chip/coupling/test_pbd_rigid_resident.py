"""One fixed-pose PBD sample and one sleep commit, joined in resident storage."""

from dataclasses import replace
from functools import cache, partial
from types import ModuleType

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, layout, step_extension
from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.sim import Sim
from neuron_sim.pbd.core import pbd_step_state
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.types import Binding
from tests.support.cases import pbd_wake as wake
from tests.support.cases import capability_extension_cases as slider
from tests.coupling.pbd_rigid.test_pbd_wake import Errors
from tests.support import extension_case_runner
from tests.support.score_merge import SOLVER

pytestmark = pytest.mark.chip

SEGMENT = 'pbd_sleep_advance'
DT = wake.MODEL.dt
COUNTS = (1, 7, 7, 16)
REQUIRED = (SEGMENT, 'pbd_frame_history', 'pbd_rigid_exchange_initialize', 'pbd_rigid_exchange_sweep',
            'pbd_rigid_exchange_recover', 'pbd_rigid_snapshot', 'pbd_rigid_commit', 'coupling_wrench_merge',
            'step_sleep')


def _ports(fields, acceleration):
    args = fields.copy()
    nodes = args.pop('node_id')
    position = args.pop('position')
    topology = pbd_step_state.Plan(nodes, mode='frame')
    current = pbd_step_state.bind(topology, args.pop('timestep'), position, np.zeros_like(position), acceleration,
                                  args.pop('inv_mass'), args.pop('valid'), {})
    args.pop('history')
    ports = pbd_rigid_ports.bind_joint(current, link_nodes=nodes[args.pop('bindings')],
                                       link_bodies=args['rigid_id'][args.pop('body_id')], **args)
    return current, ports


@cache
def _pipeline(topology, spec):
    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as coupling_wrench_merge
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident
    from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor

    runner = pbd_rigid_resident.build(topology, spec)
    sample = runner.plan
    template = Sim(slider.XML)
    step_sleep.enable(template, **{key: value for key, value in vars(wake.MODEL).items() if key != 'dt'})
    advance, = step_extension.declarations(template._model)
    sleep = step_sleep.build(template._model)
    merge = coupling_wrench_merge.build((spec.bodies, (('pbd', True, spec.links, spec.iterations),)))
    pose = {name: 'sleep_' + name.removeprefix('pr_').removeprefix('predicted_')
            for name in ('pr_xpos', 'pr_xquat', 'pr_predicted_xpos', 'pr_predicted_xquat')}
    state = [field for field in runner.extension.state if field.name not in pose]
    state.extend(field for field in advance.state if field.name in sleep.input_names + sleep.writes)
    inputs = {name: name for name in sample.inputs if name not in pose}
    inputs.update({name: name for name in sleep.input_names if name != 'sleep_xfrc_applied'})
    outputs = {name: 'sample_' + name for name in sample.outputs if name not in pose}
    published = {name: 'sample_' + name for name in sample.outputs}
    values = {local: sample.values[sample.outputs[name]] for name, local in published.items()}
    stages = [Stage('sample', sample, {name: pose.get(name, name) for name in sample.inputs}, published)]
    sources = dict(xipos='sleep_xpos', fixed='sleep_fixed', point=published['pr_rigid_anchor'],
                   reaction=published['pr_delta_multiplier_0'], gate='pr_constraint_valid',
                   active='pr_constraint_valid', no_response=published['pr_no_response_0'], step_end='pr_timestep')
    auxiliary = {}
    for port, shape, dtype in zip(merge.input_names, merge.shapes, merge.dtypes, strict=True):
        if port not in sources:
            key = sources[port] = 'settle_' + port
            state.append(layout.FieldSpec(key, shape[2:], 'int' if dtype == np.int32 else 'real', 'state', key))
            inputs[key] = key
        auxiliary['raw_' + port] = Tensor((spec.bodies,) if port == 'fixed' else shape[2:], dtype)
    targets = {}
    for port in merge.writes:
        key = 'settle_' + port
        integer = port == 'source_valid'
        shape = (spec.links, 1) if integer else (spec.bodies, 6 if port == 'xfrc_applied' else 3)
        state.append(layout.FieldSpec(key, shape, 'int' if integer else 'real', 'state', key))
        local = outputs[key] = targets['raw_' + port] = 'merged_' + port
        values[local] = auxiliary['raw_' + port] = Tensor(shape, np.int32 if integer else np.float32)
    reads = {'raw_' + name: sources[name] for name in merge.input_names}
    leaf = replace(merge, input_names=tuple(reads), output_names=tuple(targets))
    stages.append(Stage('settle', leaf, reads, targets, auxiliary=auxiliary))
    loads = {name: name for name in sleep.input_names}
    loads['sleep_xfrc_applied'] = outputs['settle_xfrc_applied']
    commits = {name: 'next_' + name for name in sleep.writes}
    stages.append(Stage('advance', sleep, loads, commits))
    values.update({local: name for name, local in commits.items()})
    outputs.update(commits)
    binding = Binding(SEGMENT, tuple(inputs), tuple(outputs))
    extension = step_extension.StepExtension(binding, 'advance', tuple(state))
    return runner, extension, Plan(inputs, values, tuple(stages), outputs)


def _build(model, G=1):
    assert G == 1
    return model.stat[SEGMENT]


def _trajectory(scenario, count, seed):
    """Use the prescribed COM offsets as external pulses, not position overwrites."""
    velocity = np.zeros((count, len(wake.BODY), 3), np.float32)

    def exchange(**fields):
        nonlocal velocity
        offset = fields['predicted_position'] - fields['xpos'][:, wake.BODY]
        acceleration = offset / DT**2
        if scenario == 'broken':
            live = fields['constraint_valid']
            live[:, fields['body_id'] == 0] &= live.all(axis=1, keepdims=True)
        fields['predicted_position'] = _predict(fields, velocity, acceleration)
        result = pbd_rigid_exchange.run(**fields)
        velocity = result.velocity
        drives.append((fields, acceleration))
        return result

    drives = []
    trace = list(wake.frames(scenario, count, seed, exchange=exchange))
    return [(replace(frame, exchange_inputs=fields), accel)
            for frame, (fields, accel) in zip(trace, drives, strict=True)]


def _predict(fields, velocity, acceleration):
    return pbd_predict(DT, fields['position'], velocity, fields['inv_mass'], acceleration,
                       (0, 0, 0), fields['valid']).predicted_position


def _prepare(sequence):
    first = sequence[0][0]
    initial = {'sleep_' + name: getattr(first.sleep_inputs, name) for name in step_sleep.PORTS.reads
               if getattr(first.sleep_inputs, name).size and name != 'xfrc_applied'}
    initial['settle_end'] = np.full((*first.outputs['enabled'].shape, 1), DT, np.float32)
    frames = []
    for frame, acceleration in sequence:
        fields = frame.exchange_inputs
        position = fields['position']
        current, ports = _ports(fields, acceleration)
        runner, extension, plan = _pipeline(current.plan, ports.spec)
        packed = runner.inputs(current, ports, np.ones(len(position), bool), initial=not frames)
        if not frames:
            initial.update({name: value for name, value in packed.items() if name in plan.inputs})
        drive = {name: packed[name] for name in ('pr_routes', 'pr_identity', 'pr_constraint_valid', 'pr_acceleration')}
        drive['settle_body_id'] = np.broadcast_to(fields['body_id'][None, :, None], packed['pr_constraint_valid'].shape)
        frames.append(drive)
    path = ops.label(SEGMENT, 'kernel')
    module = ModuleType(path)
    module.BINDING = extension.binding
    module.build_resident = _build
    assert ops.provide(SEGMENT, 'kernel', module).BINDING == extension.binding
    return replace(extension, static_config=((SEGMENT, plan),)), initial, frames


def _replay(entry, frame):
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import _pack_old

    fields = frame.exchange_inputs.copy()
    history = fields['history']
    if history is not None:
        history = history._replace(multiplier=entry['pr_old'][..., -3:])
    fields.update(position=entry['pr_position'], history=history)
    for name in ('xpos', 'xquat'):
        fields[name] = fields['predicted_' + name] = entry['sleep_' + name]
    prediction = _predict(fields, entry['pr_velocity'], entry['pr_acceleration'])
    joint = pbd_rigid_exchange.run(**dict(fields, predicted_position=prediction))
    state = frame.sleep_inputs.replace(**{name: entry['sleep_' + name] for name in step_sleep.PORTS.reads
                                         if 'sleep_' + name in entry})
    load = np.zeros_like(state.xfrc_applied)
    for slot, body in enumerate(fields['body_id']):
        load[:, body, :3] -= joint.multiplier[:, slot] / DT**2
    result = sleep_step.run(wake.MODEL, state.replace(xfrc_applied=load))
    values = {'sleep_' + name: getattr(result, name) for name in step_sleep.PORTS.writes}
    mask = joint.history.valid[..., None]
    values.update(pr_position=joint.position, pr_velocity=joint.velocity, pr_multiplier=joint.multiplier,
                  pr_distance_predicted_position=prediction, pr_delta_multiplier_0=joint.delta_multiplier[:, 0],
                  pr_previous_multiplier=joint.previous_multiplier, settle_xfrc_applied=load,
                  settle_body_impulse=load[..., :3] * DT, pr_active=joint.active[..., None].astype(np.float32),
                  pr_claimed_slot=joint.claimed_slot[..., None].astype(np.float32),
                  pr_solved=mask.astype(np.float32), settle_source_valid=mask.astype(np.int32),
                  pr_no_response_0=joint.no_response[:, 0, :, None].astype(np.int32),
                  pr_old=_pack_old(joint.history, len(load), 1, len(fields['link_id'])))
    return values


def _join(parts):
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def _groups(batch):
    start = 0
    for count in COUNTS:
        yield {name: value[start:start + count] for name, value in batch.items()}
        start += count


def _reference(entry, trace):
    index = int(entry['time'][0] / DT)
    np.testing.assert_array_equal(entry['time'], index * DT)
    expected = _join([_replay(group, sequence[index][0])
                      for group, sequence in zip(_groups(entry), trace, strict=True)])
    exact = ('sleep_quiet_time', 'sleep_xfrc_applied', 'pr_active', 'pr_claimed_slot', 'pr_solved')
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' and name not in exact else 'exact')
             for name, value in expected.items()}
    return expected, rules


def score(*, level, frame, entry, actual, trace, errors=None):
    """Validate event ownership and the actual per-link solve before reference merging."""
    expected, rules = _reference(entry, trace)
    assert frame == int(entry['time'][0] / DT)
    extension_case_runner.compare({name: actual[name] for name in expected}, expected, rules, len(entry['time']))
    equal = np.testing.assert_array_equal
    equal(actual['pr_old'][..., :-3], expected['pr_old'][..., :-3])
    equal(actual['pr_old'][..., -3:], actual['pr_multiplier'])
    fixed = entry['pr_inv_mass'][..., 0] == 0
    equal(actual['pr_position'][fixed], entry['pr_position'][fixed])
    solved = expected['pr_solved'][..., 0].astype(bool)
    equal(actual['pr_multiplier'][~solved], 0)
    routes = entry['pr_routes'].astype(int)
    rows = np.arange(len(routes))[:, None]
    gap = entry['sleep_xpos'][rows, routes[..., 1]] - expected['pr_distance_predicted_position'][rows, routes[..., 0]]
    if errors is None:
        errors = Errors(np.float32)
    errors.solve(np.broadcast_to(4 * np.eye(3), (solved.sum(), 3, 3)), gap[solved].astype(float),
                 actual['pr_delta_multiplier_0'][solved], expected['pr_multiplier'][solved])
    source = np.any(actual['settle_xfrc_applied'] != 0, axis=-1)
    equal(source, np.any(expected['settle_xfrc_applied'] != 0, axis=-1))
    equal(actual['sleep_wake'], source[:, [0, 0, 0, 3, 3]])
    equal(actual['sleep_first_awake'], actual['sleep_wake'] & entry['sleep_sleeping'])
    frozen = actual['sleep_sleeping'] & entry['sleep_sleeping']
    for name in ('sleep_xpos', 'sleep_xquat', 'sleep_qvel', 'sleep_qacc_warmstart'):
        equal(actual[name][frozen].tobytes(), entry[name][frozen].tobytes())
    return slider.score(level=level, frame=frame, entry=entry, actual=actual)


def cases(capability, seed):
    if capability != 'pbd_sleep':
        raise ValueError('expected pbd_sleep')
    trace = [_trajectory(name, count, seed) for name, count in zip(wake.SCENARIOS, COUNTS, strict=True)]
    extensions, initial, drives = zip(*map(_prepare, trace), strict=True)
    initial = _join(initial)
    frames = [_join(parts) for parts in zip(*drives, strict=True)]
    inputs = dict(time=np.zeros(sum(COUNTS), np.float32))
    reference = partial(_reference, trace=trace)
    expected, _ = reference(initial | inputs | frames[0])
    solve = ('qacc', 'qfrc_constraint')
    yield dict(capability=capability, name='pbd_wake', source=slider.XML, nenv=sum(COUNTS), segments=REQUIRED,
               extensions=extensions[:1], initial=initial, frames=frames, inputs=inputs, models={},
               read_inputs=('qpos', 'qvel', 'qacc_warmstart', 'qfrc_applied'), specialty={SOLVER: solve},
               outputs=(*expected, *solve), reference=reference, score=partial(score, trace=trace))


@pytest.fixture(scope='module', params=('3', '4'))
def measured(request):
    case, = cases('pbd_sleep', 19)
    previous = {}
    sim, allocations = extension_case_runner.warm_up(case, snapshot=previous)
    assert allocations['bytes'] > 0 and allocations['tensors'] > 0
    sim.reset()
    sim.write(**case['inputs'])
    exits = []
    errors = Errors(np.float32)
    for index, drive in enumerate(case['frames']):
        sim.write(**drive)
        entry = sim.read(*previous)
        for name, value in (previous | drive).items():
            assert entry[name].tobytes() == value.tobytes(), (index, name)
        sample = extension_case_runner.measure(sim, case['nenv'], REQUIRED)
        assert sample['accounting']['host_copies'] == sample['accounting']['host_segments'] == 0
        previous = sim.read(*previous)
        actual = sim.read(*case['outputs'])
        args = dict(level=request.param, frame=index, entry=entry, actual=actual)
        results = list(case['score'](**args, errors=errors))
        assert len(results) == case['nenv'] and all(row.ok for result in results for row in result.result)
        exits.append(args)
    yield case, exits
    launcher.set_recorder(None)


def test_first_commit(measured):
    _, exits = measured
    errors = Errors(np.float32)
    for args in exits:
        actual, entry = args['actual'], args['entry']
        first = actual['sleep_first_awake']
        if not first.any():
            continue
        impulse = actual['settle_body_impulse'][first].astype(float)
        velocity = impulse * entry['sleep_inv_mass'][first, None]
        errors.check('velocity', actual['sleep_qvel'][first, :3], velocity)
        errors.check('position', actual['sleep_xpos'][first], entry['sleep_xpos'][first] + DT * velocity)
    assert errors.peaks


@pytest.mark.parametrize('scenario', wake.SCENARIOS)
def test_component_history(measured, scenario):
    case, exits = measured
    group = wake.SCENARIOS.index(scenario)
    sequence = case['score'].keywords['trace'][group]
    first = np.full_like(sequence[0][0].outputs['first_step'], -1)
    peak = 0.
    for args, (reference, _) in zip(exits, sequence, strict=True):
        actual = list(_groups(args['actual']))[group]
        first = np.where((first < 0) & actual['sleep_first_awake'], reference.step, first)
        np.testing.assert_array_equal(first, reference.outputs['first_step'])
        for name in ('wake', 'first_awake', 'sleeping', 'active', 'body_island', 'quiet_time'):
            np.testing.assert_array_equal(actual['sleep_' + name], reference.outputs[name])
        for key, name in (('pr_position', 'node_position'), ('pr_multiplier', 'multiplier'),
                          ('settle_xfrc_applied', 'load'), ('sleep_xpos', 'xpos'), ('sleep_qvel', 'qvel')):
            target = reference.outputs[name].astype(float)
            ratio = abs(actual[key] - target) / (extension_case_runner.EPS * (1 + abs(target)))
            peak = max(peak, float(ratio.max()))


@pytest.mark.parametrize(('fault', 'field'), [('missed', 'sleep_wake'), ('leak', 'sleep_wake'),
                                            ('duplicate', 'settle_xfrc_applied'), ('double_commit', 'sleep_qvel')])
def test_reject_corruption(measured, fault, field):
    case, exits = measured
    args = next(item for item in exits if item['actual']['sleep_first_awake'][0, 0])
    actual = args['actual'].copy()
    actual[field] = actual[field].copy()
    if fault in ('duplicate', 'double_commit'):
        actual[field][0, 0] *= 2
    elif fault == 'leak':
        actual[field][0, 3:] = True
    else:
        actual[field][0, :3] = False
    with pytest.raises(ValueError, match=field):
        list(case['score'](**dict(args, actual=actual)))
