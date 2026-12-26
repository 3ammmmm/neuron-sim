import copy
import json
from dataclasses import replace
from statistics import median

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.primitives.support.reference import jac
from tests.support.chip_probe import SIZES, Probe, empty_launch
from tests.constraint.core import test_connect_rows_replay as connect
from tests.constraint.core import test_joint_equality_replay as joint
from tests.constraint.core import test_point_jacobian_replay as points
from tests.constraint.core import test_tendon_equality_replay as tendon
from tests.constraint.core import test_weld_rows_replay as weld
from tests.constraint.core.test_joint_tendon_assembly import mjm as mjm
from neuron_sim.constraint.core.constraint_equality_tendon.static import STAGES
from tests.constraint.core import test_efc_jac as cases
from tests.runtime.test_connect_weld_assembly import _model
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

SEGMENTS = tuple('constraint_equality_' + family for family in ('connect', 'weld', 'joint', 'tendon'))
NAMES = ('_efc_jac', *SEGMENTS)
MODEL = 'constraints'
COMPARE = 'python tests/support/mujoco_reference/kernel_compare.py --segment {} --levels 3,4 --models constraints'
connect_packet, weld_packet = connect.packet, weld.packet
joint_packet, tendon_packet = joint.packet, tendon.packet


def compare_record(folder, name):
    lines = (folder / f'rows_equality-{name.split("_")[-1]}.log').read_text().splitlines()
    comparison, = [line for line in lines if line.startswith('[pass] level 3 ')]
    summary, = [line for line in lines if line.startswith('kernel_compare segment=')]
    timing, = [json.loads(line.removeprefix('note: level 4 timing ')) for line in lines if line.startswith('note: level 4 timing ')]
    assert any('reference_not_called' in line and 'pass' in line for line in lines)
    segment = summary.split()[1].removeprefix('segment=')
    return dict(command=COMPARE.format(name), exit_code=int(summary.split()[-1]), summary=summary,
                level3=dict(segment=segment, model=MODEL, nenv=128, result=comparison), level4=timing)


def check_compare(records):
    assert set(records) == set(SEGMENTS)
    samples = set()
    for name, record in records.items():
        assert record['command'] == COMPARE.format(name) and record['exit_code'] == 0
        assert record['summary'] == f'kernel_compare segment={name}  level 3: pass  level 4: pass  → exit code 0'
        assert record.get('level3') == dict(segment=name, model=MODEL, nenv=128,
                                           result='[pass] level 3 constraints/constraints.xml nenv=128 seed=0 group=0')
        timing = record['level4']
        assert timing['segment'] == name and timing['device'] == 'trn'
        for size, run in zip(SIZES, timing['runs'], strict=True):
            assert run['model'] == MODEL and run['nenv'] == size
            times = tuple(run['seconds'])
            assert len(times) == 5 and all(np.isfinite(sec) and sec > 0 for sec in times)
            assert times not in samples
            samples.add(times)
            assert run['best'] == min(times) and run['env_per_second'] == size / min(times)


def repeat(probe):
    probe.launch()
    first = probe.read()
    probe.launch()
    for left, right in zip(first, probe.read(), strict=True):
        assert np.isfinite(left).all()
        assert left.tobytes() == right.tobytes()
    return first


def check_fields(name, actual, expected, model):
    tolerances = chip_measure.metrics.Tolerances.load().for_model(model)
    assert tolerances.has_chip()
    for key, value in actual.items():
        reference = getattr(expected, key)
        discrete = reference.dtype.kind in 'biu'
        floor, tol = (0, 0) if discrete else tolerances.lookup(name, key, 'chip')
        result = chip_measure.metrics.check_array(key, value, reference, floor, tol, np.float32, exact_int=discrete)
        assert result.ok, result.line()


def bind_rows(probe, size):
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    model, data = _testing.fixture(kernel.segment, MODEL, size, 42)
    active = data.eq_active.copy()
    active[::3] = False
    data = data.replace(eq_active=active, **{name: np.full_like(getattr(data, name), 17) for name in kernel.writes})
    expected = launcher.run_segment(model, data, kernel.segment, device='reference')
    probe.view = _testing.resident_view(model, data)
    actual = dict(zip(kernel.writes, repeat(probe), strict=True))
    check_fields(kernel.segment, actual, expected, MODEL)


def bind_jac(probe, model, size):
    args = cases.inputs(model, size // 128, 1, 1)
    packed = [arg.reshape(size, 1, *arg.shape[2:]) for arg in args[:3]]
    probe.bind(*packed)
    expected = cases.references(model, args, [(0, model.nbody - 1)], False)
    cases.check(repeat(probe), expected, MODEL)


def benchmark(name, *, timed=False):
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(testing.model(MODEL))
    probe = Probe(_testing._module(name).build(model))
    runs = {}
    for size in SIZES:
        if name == '_efc_jac':
            bind_jac(probe, model, size)
        else:
            bind_rows(probe, size)
        batches = size // 128
        if timed:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            baseline = empty_launch()
            runs[str(size)] = dict(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                                   fixed_us=baseline, fixed_fraction=baseline / launch,
                                   us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


@pytest.mark.parametrize('name', SEGMENTS)
def test_launcher(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(name, MODEL, 129, 1, 7, device='trn')
    _testing.check_against_reference(name, 'pendula', 7, 1, 7, device='trn')


def frozen_rows(name, path, size):
    from tests.support import kernel_contract_checks as _testing

    if name == connect.BINDING.segment:
        return connect.restore(path, size)[:3]
    if name == joint.BINDING.segment:
        return joint.restore(path, size)
    with np.load(path, allow_pickle=False) as archive:
        if name == tendon.BINDING.segment:
            model, data = tendon.restore(archive, size)
            order = slice(size)
        else:
            assert name == weld.BINDING.segment
            source = mujoco.MjModel.from_binary_path('weld.mjb', assets={'weld.mjb': archive['mjb'].tobytes()})
            model = loader.put_model(source).cast(np.float32)
            order = np.arange(size) % len(archive['eq_active'])
            inputs = {key: archive[key][order] for key in weld.BINDING.reads}
            data = loader.make_data(model, size, np.float32).replace(**inputs)
        return model, data, {key: archive['expected_' + key][order] for key in _testing._module(name).BINDING.writes}


def _source(model, index):
    state = mujoco.MjData(model)
    state.qpos[:] = [.125, -.25, -.125, .5]
    state.qpos[[1, 3]] += ((0, 0), (.25, 0), (0, -.5))[index % 3]
    state.qvel[:] = [.25, -.5, .75, .125]
    return state


def _frame(changed_anchor=False):
    mjm = _model()
    if changed_anchor:
        mjm.eq_data[mjm.equality('link').id, 1] += .375
    model = loader.put_model(mjm).cast(np.float32)
    base = mujoco.MjData(mjm)
    base.joint('link1').qpos[:3] += [.125, -.25, .0625]
    base.joint('weld2').qpos[3:] = [.8, 0, .6, 0]
    base.qvel[:] = np.arange(mjm.nv) / 16
    states = [copy.copy(base) for _ in range(4)]
    states[1].joint('weld2').qpos[3:] = [.8, .6, 0, 0]
    states[2].eq_active[:] = True, False
    states[3].eq_active[:] = False, True
    prepared = testing.staged(mjm, states, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM')
    assert all(state.nefc == 0 for state in prepared)
    data = loader.put_data(mjm, prepared, model, np.float32)
    assert not data.efc_active.any()
    solved = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
    return mjm, model, data, solved


@pytest.mark.parametrize('name', SEGMENTS)
@pytest.mark.parametrize('present', [True, False])
def test_replay(name, mjm, present, request):
    from tests.support import kernel_contract_checks as _testing

    if present:
        path = request.getfixturevalue(name.removeprefix('constraint_equality_') + '_packet')
        model, data, reference = frozen_rows(name, path, 129)
    elif name not in SEGMENTS[:2]:
        _, model, data, _ = _frame()
    else:
        model = loader.put_model(mjm).cast(np.float32)
        prepared = testing.staged(mjm, [_source(mjm, index) for index in range(3)], *STAGES)
        data = loader.put_data(mjm, prepared, model, np.float32)
    layout = make_constraint_layout(model)
    rows = next((family.rows for family in layout.families if 'constraint_' + family.name == name), None)
    assert (rows is not None) == present
    outside = np.ones(layout.nefc_max, bool)
    if present:
        outside[rows] = False
    assert outside.any()
    fields = (*_testing._module(name).BINDING.writes, 'efc_id', 'efc_type')
    sentinels = ('efc_id', 'efc_type') if present else fields
    data = data.replace(**{key: np.full_like(getattr(data, key), 7) for key in sentinels})
    expected = data.replace(**reference) if present else data
    if present:
        assert expected.efc_active[:, rows].any() and np.any(expected.efc_J[:, rows])
    state = launcher.run_segment(model, data, name, device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    actual = _testing.resident_view(model, state).read(*fields)
    check_fields(name, actual, expected, MODEL if present and name != weld.BINDING.segment else '*')
    for key in fields:
        np.testing.assert_array_equal(actual[key][:, outside], getattr(data, key)[:, outside])


def test_frozen_points(tmp_path):
    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from tests.support import kernel_contract_checks as _testing

    path = tmp_path / 'points.npz'
    points.freeze(path, 129, seed=204)
    model = loader.put_model(testing.model('pendula'))
    with np.load(path, allow_pickle=False) as packet:
        bodies = tuple(packet['bodies'].tolist())
        probe = Probe(_efc_jac.build(model, bodies=bodies))
        order = np.arange(256) % 129
        probe.bind(*(packet[key][order, None] for key in ('cdof', 'subtree_com', 'points')))
        for field, tile in zip(('jacp', 'jacr'), repeat(probe), strict=True):
            got = tile[:129].reshape(packet[field].shape)
            _testing.assert_kernel_fields('constraint_assemble', 'pendula', {'efc_J': got}, {'efc_J': packet[field]})


def inline_probe(kernel, args, expected):
    reads = tuple(f'arg{index}' for index in range(len(args)))
    writes = tuple(f'out{index}' for index in range(len(expected)))
    return Probe(replace(kernel, reads=reads, writes=writes, input_dtypes=tuple(arg.dtype for arg in args)))


def inline_run(probe, args):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    runtime, _ = _device._runtime()
    group = probe.kernel.G
    # Arrays are partition rows (128, G, ...); a packed kernel takes them as 128 * G environment rows under
    # envs_per_partition=G, and Probe.read restores the partition rows. Integer inputs keep their dtype.
    state = _device.DeviceData(128 * group, np.float32, {}, {}, {}, envs_per_partition=group)
    outputs = [np.zeros(shape, np.float32) for shape in probe.shapes]
    for name, array in zip((*probe.kernel.reads, *probe.kernel.writes), (*args, *outputs), strict=True):
        if group > 1:
            assert array.shape[:2] == (128, group), (name, array.shape)
            array = np.ascontiguousarray(array.reshape(128 * group, *array.shape[2:]))
        state.fields[name] = (array.shape[1:], array.dtype)
        state.tensors[name] = [runtime.NrtpyTensor.from_numpy(array, name, core_id=0)]
    probe.view = _testing.resident_view(probe, state)
    return repeat(probe)


@pytest.mark.parametrize('name,group', [('pendula', 1), ('pendula', 2), ('pendula', 4),
                                        ('humanoid', 1), ('humanoid', 4)])
def test_routes(name, group):
    kernel, args, expected = cases.combined(name, group)
    probe = inline_probe(kernel, args, expected)
    original = inline_run(probe, args)
    cases.check(original, expected, name)
    sizes = {1: (7, 1), 2: (129,)}.get(group, ()) if name == 'pendula' else ()
    for size in sizes:
        for pad in (0, -13):
            for arg in args:
                arg.reshape(-1, *arg.shape[2:])[size:] = pad
            actual = inline_run(probe, args)
            cases.check(actual, expected, name, size)
            for left, right in zip(original, actual, strict=True):
                assert left.reshape(128 * group, -1)[:size].tobytes() == right.reshape(128 * group, -1)[:size].tobytes()


@pytest.mark.parametrize('cap', [1, 4])
def test_contact_stream(cap):
    import nki.language as nl
    from neuron_sim.constraint.core import efc_jac as _efc_jac

    xml = f'''<mujoco><custom><numeric name="max_contact_points" data="{cap}"/></custom><worldbody>
    <geom type="plane" size="1 1 .1"/><body><joint/><geom size=".1"/></body>
    <body><joint/><geom size=".1"/></body></worldbody></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    layout = make_contact_layout(model)
    args = cases.inputs(model, 1, layout.ncon_max, layout.ncand)
    pairs = model.geom_bodyid[layout.pair_geom]
    sizes = [(model.nv, 6), (model.nbody, 3), (layout.ncon_max, 3), (layout.ncon_max, 1, nl.int32)]

    def emit(cx, cdof, com, points, cand):
        dest = cx.temp(layout.ncon_max * model.nv, 3)
        def use(context, slot, pos, rot):
            context.issue('sub', dest.rows(slot*model.nv, model.nv), pos, rot)
        _efc_jac.emit_contact(cx, model, cdof, com, points, cand, consume=use)
        single = _efc_jac.emit_jac(cx, model, cdof, com, points, (1,) * layout.ncon_max)
        return dest, *single

    kernel = _efc_jac._wrapper(model, 1, sizes, emit)
    compacted = layout.ncand > layout.ncon_max
    assert bool(kernel.instructions['Tensor']) == compacted
    pos, rot = cases.references(model, args, pairs, compacted)
    single = cases.references(model, args, [(0, 1)] * layout.ncon_max, False)
    expected = (pos-rot, *single)
    probe = inline_probe(kernel, args, expected)
    cases.check(inline_run(probe, args), expected, 'pendula')


def test_candidate_block_boundary():
    import nki.language as nl
    from neuron_sim.constraint.core import efc_jac as _efc_jac

    model = loader.put_model(testing.model('humanoid'))
    pairs = [(index % model.nbody, (index + 7) % model.nbody) for index in range(131)]
    args = cases.inputs(model, 1, 1, len(pairs))
    args[-1].flat[:] = np.resize([-1, 0, 1, 127, 128, 129, 130, 131], 128)
    expected = cases.references(model, args, pairs, True)
    kernel = _efc_jac._wrapper(model, 1, [(model.nv, 6), (model.nbody, 3), (1, 3), (1, 1, nl.int32)],
                               lambda cx, cdof, com, points, cand:
                               _efc_jac.emit_pair(cx, model, cdof, com, points, pairs, contact_cand=cand))
    probe = inline_probe(kernel, args, expected)
    cases.check(inline_run(probe, args), expected, 'humanoid')


@pytest.mark.parametrize('name', ['pendula', 'humanoid'])
def test_static_single_body(name):
    from neuron_sim.constraint.core import efc_jac as _efc_jac

    mjm = testing.model(name)
    model = loader.put_model(mjm)
    bodies = (0, model.nbody - 1, model.nbody // 2, 1)
    args = cases.inputs(model, 1, len(bodies), 1)[:3]
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 7, 301), 'mj_forward'), model, np.float32)
    args[0][:7, 0], args[1][:7, 0] = data.cdof, data.subtree_com
    expected = jac(model, data, args[2][:7, 0], bodies)
    probe = Probe(_efc_jac.build(model, bodies=bodies))
    actual = probe.run(*args)
    cases.check(tuple(tile[:7] for tile in actual), expected, name)


def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(testing.model('humanoid'))
    assert _efc_jac.build(model) is _efc_jac.build(model)
    assert _testing.check_capacity('_efc_jac', 'humanoid', 4, device='trn') < _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='nv=27.*212984'):
        _efc_jac.build(model, 1024)


def measure(folder):
    from neuron_sim.runtime import device as _device

    records = {name: compare_record(folder, name) for name in SEGMENTS}
    check_compare(records)
    _device._runtime()
    kernels = {name: benchmark(name, timed=True) for name in NAMES}
    measurements = {name: chip_measure.measure(name, [MODEL], 128, 0) for name in SEGMENTS}
    return dict(model=MODEL, device='trn', target='trn2', G=1, kernels=kernels, measurements=measurements,
                compare=records, busy_cycles='Unavailable; instruction counts are not utilization.',
                timing='Blocking execute only; fixed_us is the median of 1000 time <- time launches after each run.',
                resources='Post-allocation BIR per launch; union of non-reserved SB byte ranges per partition.')
