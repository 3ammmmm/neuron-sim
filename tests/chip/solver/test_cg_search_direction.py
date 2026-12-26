import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from tests.support.chip_probe import Probe
from tests.primitives.test_cg_preconditioned_gradient import reconstruct
from tests.support.cases.cg_direction_cases import DirectionInputs, reference_direction
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

KEY = 'solve_cg@training'
TOLS = metrics.Tolerances.load()


def problem():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="CG" gravity="0 0 0" tolerance="0" iterations="2" ls_iterations="4">
        <flag island="disable"/></option>
      <default><joint type="slide" range="-1 1" solimplimit=".8 .8 .01"/>
        <geom mass="2" size=".1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint/><geom/></body><body><joint/><geom/></body></worldbody></mujoco>''')
    sources = []
    for index, scale in enumerate((1., 2., .5, 4.)):
        order = [0, 1] if index % 2 == 0 else [1, 0]
        for warm, aref in [([2., 2.], [1.5, .75]), ([1.75, .25], [.875, .75])]:
            source = mujoco.MjData(mjm)
            source.qpos[:] = -1.001
            mujoco.mj_forward(mjm, source)
            assert source.nefc == 2 and source.ne == source.nf == 0
            np.testing.assert_array_equal(source.efc_J.reshape(2, 2), np.eye(2))
            source.efc_aref[:] = scale * np.array(aref)[order]
            source.efc_D[:] = source.efc_D.astype(np.float32)
            source.efc_R[:] = 1 / source.efc_D
            source.qacc_warmstart[:] = scale * np.array(warm)[order]
            sources.append(source)
    model = loader.put_model(mjm).cast(np.float32)
    return mjm, model, sources, loader.put_data(mjm, sources, model, np.float32)


def faults(model, rows):
    from neuron_sim.solver.cg import cg_precondition_gradient as _cg_precondition_gradient, cg_signed_direction as _cg_signed_direction
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    cx = _conv.Context(1)
    cx.model = model
    fields = {name: cx.temp(model.nv, 1) for name in
              ('Ma', 'qfrc_smooth', 'grad', 'gradold', 'Mgradold', 'searchold', 'qLDiagInv')}
    fields.update(qLD=cx.temp(model.nC, 1), efc_J=cx.temp(rows, model.nv), old_force=cx.temp(rows, 1))
    generalized = _matvec.emit_jtf(cx, fields['efc_J'], fields['old_force'])
    wrong = cx.binary('sub', fields['Ma'], fields['qfrc_smooth'])
    cx.issue('sub', wrong, wrong, generalized)
    pre = _cg_precondition_gradient.emit(cx, fields['qLD'], fields['qLDiagInv'], wrong)

    def direction(grad, mgrad):
        return _cg_signed_direction.emit(cx, grad, fields['gradold'], mgrad, fields['Mgradold'], fields['searchold'])

    outputs = dict(stale_grad=wrong, stale_pre=pre, stale_force_search=direction(wrong, pre),
                   stale_pre_search=direction(fields['grad'], fields['Mgradold']))
    return solve_cg._leaf('active_residual_faults', cx, fields, outputs)


def chip(probe, args):
    from neuron_sim.runtime import device as _device

    leaf = probe.kernel
    state = _device.DeviceData(128, np.float32, {}, {}, {})
    for key, array, shape, dtype in zip(leaf.input_names, args, leaf.shapes, leaf.dtypes, strict=True):
        assert array.shape == shape and array.dtype == dtype
        state.fields[key] = (shape[1:], array.dtype)
        state.tensors[key] = [_device._upload_batch(array, key, None)]
    for key, shape in zip(leaf.output_names, probe.shapes, strict=True):
        integer = key in ('entry_active', 'rounds', 'solver_niter', 'next_active', 'committed')
        state.fields[key] = (shape[1:], np.dtype(np.int32 if integer else np.float32))
        state.tensors.setdefault(key, [None])
    events = []
    _device._launch(probe, state, leaf, events)
    event, = events
    assert event['executed'] == 'chip' and event['seconds'] > 0 and state.written == set(leaf.output_names)
    return tuple(_device.read_field(state, key) for key in leaf.output_names)


def replay(model, data, execute):
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

    calls = []

    def launch(leaf, *args):
        values = execute(leaf, args)
        calls.append((leaf.segment, dict(zip(leaf.input_names, args, strict=True)),
                      dict(zip(leaf.output_names, values, strict=True))))
        return values

    solve_cg.build(model).run(data, launch)
    assert [call[0] for call in calls] == ['cg_start', 'cg_iteration', 'cg_iteration']
    (_, _, start), (_, before, first), (_, after, second) = calls
    for key in ('grad', 'gradold', 'Mgradold', 'searchold', 'Ma', 'Jaref', 'efc_force', 'qfrc_constraint'):
        np.testing.assert_array_equal(after[key], first[key])
    for current in (first, second):
        assert np.all(current['committed'][:data.nenv] == 1)
    np.testing.assert_array_equal(first['gradold'], before['grad'])
    np.testing.assert_array_equal(first['searchold'], first['direction'])
    np.testing.assert_array_equal(second['gradold'], after['grad'])
    leaf = faults(model, data.efc_J.shape[1])
    ports = dict(after, old_force=start['efc_force'])
    launch(leaf, *(ports[key] for key in leaf.input_names))

    def flatten(fields):
        return {key: value[:data.nenv].reshape(data.nenv, -1) for key, value in fields.items()}

    return (flatten(before), flatten(first), flatten(after), flatten(second), flatten(calls[-1][2]))


def references(mjm, model, sources, data, before, after):
    mass = np.empty((data.nenv, model.nv, model.nv))
    for env, source in enumerate(sources):
        mujoco.mj_fullM(mjm, source, mass[env])
    for state in (before, after):
        ctx = _solver.init_context(model, data, state['qacc'])
        for field in ('efc_force', 'qfrc_constraint'):
            floor, tol = TOLS.lookup(KEY, field, 'kernel')
            check = metrics.check_array(field, state[field], getattr(ctx, field), floor, tol, np.float32)
            assert check.ok, check.line()
        np.testing.assert_array_equal(state['efc_force'] > 0, ctx.active)
        np.testing.assert_array_equal(state['efc_force'][~ctx.active], 0.)
    expected = reconstruct(mass, after['qacc'], data.qfrc_smooth, ctx.qfrc_constraint)
    inputs = DirectionInputs(after['searchold'].astype(float), expected['grad'], after['gradold'].astype(float),
                             expected['Mgrad'], after['Mgradold'].astype(float))
    _, beta, direction = reference_direction(inputs)
    coefficient, search = cg_search_direction(**inputs._asdict())
    np.testing.assert_array_equal(coefficient, beta)
    np.testing.assert_array_equal(search, direction)
    return dict(expected, search=direction)


@harness_path()
def score(mjm, model, sources, data, frames):
    before, first, after, second, bad = frames
    np.testing.assert_array_equal(before['qacc'], data.qacc_warmstart)
    np.testing.assert_array_equal(first['Mgradold'], -first['direction'])
    expected = references(mjm, model, sources, data, before, after)
    records = []
    for env, source in enumerate(sources):
        slots = np.flatnonzero(data.efc_active[env])
        np.testing.assert_array_equal(data.efc_J[env, slots], source.efc_J.reshape(2, 2))
        start = before['qacc'][env]
        search = first['direction'][env]
        alpha = first['alpha'][env, 0]
        assert alpha > 0 and first['next_active'][env, 0] == 1
        cache = dict(Ma0=before['Ma'][env], Jaref0=before['Jaref'][env, slots])
        checks = metrics.check_line_search(mjm, source, start, search, alpha, first['improvement'][env, 0],
                                           KEY, TOLS, 'kernel', '*')
        checks += metrics.check_line_update(mjm, source, start, search, alpha, after['qacc'][env],
                                            after['Ma'][env], after['Jaref'][env, slots], **cache)
        checks += metrics.check_cg_direction(mjm, source, start, None, None, None, 0., KEY, TOLS, 'kernel',
                                             grad=before['grad'][env], Mgrad=first['Mgradold'][env], search=search)
        args = (mjm, source, start, search, before['grad'][env], first['Mgradold'][env], alpha, KEY, TOLS, 'kernel')
        measured = dict(grad=after['grad'][env], Mgrad=second['Mgradold'][env], search=second['direction'][env])
        actual = metrics.check_cg_direction(*args, **cache, **measured)
        assert {row.field for row in actual} == {'cg:grad', 'cg:Mgrad', 'cg:search'}
        checks += actual
        for row in actual:
            field = row.field.removeprefix('cg:')
            checks.append(metrics.check_array(field, measured[field][None], expected[field][env:env + 1],
                                              row.floor, row.tol, np.float32))
        assert all(row.ok for row in checks), (env, [row.line() for row in checks if not row.ok])
        stale_force = metrics.check_cg_direction(*args, **cache, grad=bad['stale_grad'][env],
                                                 Mgrad=bad['stale_pre'][env], search=bad['stale_force_search'][env])
        stale_pre = metrics.check_cg_direction(*args, **cache, Mgrad=after['Mgradold'][env],
                                               search=bad['stale_pre_search'][env])

        def snapshot(state, mgrad, direction, env=env):
            values = {key: state[key][env].tolist() for key in ('qacc', 'Ma', 'Jaref', 'efc_force',
                                                                 'qfrc_constraint', 'grad')}
            return dict(values, Mgrad=mgrad[env].tolist(), search=direction[env].tolist())

        records.append(dict(env=env, slots=slots.tolist(), alpha=float(alpha),
                            mass_term=(after['Ma'][env] - data.qfrc_smooth[env]).tolist(),
                            rounds=[snapshot(before, first['Mgradold'], first['direction']),
                                    snapshot(after, second['Mgradold'], second['direction'])],
                            errors={row.field: row.err for row in actual},
                            rejected={name: sorted(row.field for row in rows if not row.ok and np.isfinite(row.err))
                                      for name, rows in [('old_force', stale_force), ('old_pre', stale_pre)]}))
    return records


def measure():
    from neuron_sim.runtime import device as _device

    probes = {}
    launches = []

    def execute(leaf, args):
        if leaf.segment not in probes:
            probes[leaf.segment] = Probe(leaf)
        result = chip(probes[leaf.segment], args)
        launches.append(leaf.segment)
        return result

    case = problem()
    frames = replay(case[1], case[3], execute)
    keys = ('instructions', 'sbuf_bytes_per_partition', 'build_sbuf_bytes_per_partition')
    stats = {name: {key: probe.stats[key] for key in keys} for name, probe in probes.items()}
    return dict(target='trn2', core=_device._CORE, dtype='float32', launches=launches, resources=stats,
                environments=score(*case, frames))


@pytest.fixture(scope='module')
def measured():
    return measure()


@pytest.mark.parametrize('index', range(8), ids=[f'{kind}-{pair}' for pair in range(4) for kind in ('add', 'drop')])
def test_transition(measured, index):
    record = measured['environments'][index]
    start, end = record['rounds']
    slots = record['slots']
    old, new = [np.array(state['Jaref'])[slots] < 0 for state in (start, end)]
    assert (old.sum(), new.sum()) == ((1, 0) if index % 2 else (0, 1))
    for state, active in [(start, old), (end, new)]:
        np.testing.assert_array_equal(np.array(state['efc_force'])[slots] > 0, active)
    assert end['Mgrad'] != start['Mgrad'] and end['search'] != start['search']


@pytest.mark.parametrize('pair', range(4))
def test_same_mass_term(measured, pair):
    add, drop = measured['environments'][2 * pair:2 * pair + 2]
    assert add['mass_term'] == drop['mass_term']
    for field in ('efc_force', 'qfrc_constraint', 'grad', 'Mgrad', 'search'):
        assert add['rounds'][1][field] != drop['rounds'][1][field]


@pytest.mark.parametrize('fault,fields', [('old_force', ['cg:Mgrad', 'cg:grad', 'cg:search']),
                                          ('old_pre', ['cg:Mgrad', 'cg:search'])])
def test_stale_input(measured, fault, fields):
    for record in measured['environments']:
        assert record['rejected'][fault] == fields, record
