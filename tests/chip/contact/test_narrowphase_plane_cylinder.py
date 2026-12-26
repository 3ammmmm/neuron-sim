import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.contact_assemble import reference as numpy_ref
from tests.support.segment_chip_measure import harness_path, metrics, mjref

pytestmark = pytest.mark.chip

XML = '''<mujoco><worldbody>
  <geom type="plane" size="2 2 .1"/>
  <body><freejoint/><geom type="cylinder" size=".4 .3"/></body>
</worldbody></mujoco>'''
WORLD = np.empty(9)
mujoco.mju_quat2Mat(WORLD, np.array([.8, .4, .4, .2]))
WORLD = WORLD.reshape(3, 3)
TOLS = metrics.Tolerances.load()
FRAMES = {
    'single': (.78, .46, [0]),
    'triangle': (.12, .24, [0, 2, 3]),
    'full': (np.pi / 4, .01, [0, 1, 2, 3]),
    'clear': (.36, .9, []),
    'return': (1.56, .37, [0, 1]),
    'reversed': (2.35, .47, [0]),
    'parallel': (0., .28, [0, 2, 3]),
    'near_parallel': (-5e-7, .27, [0, 2, 3]),
    'outside_tie': (-2e-6, .26, [0, 2, 3]),
}


def inputs(source, model, dtype, names):
    data = loader.make_data(model, len(names), dtype)
    state = mujoco.MjData(source)
    contacts = []
    for env, name in enumerate(names):
        angle, height, _ = FRAMES[name]
        state.qpos[:] = (.125 + env / 256, -.25, height, np.cos(angle / 2), 0, np.sin(angle / 2), 0)
        mujoco.mj_fwdPosition(source, state)
        data.geom_xpos[env] = state.geom_xpos @ WORLD.T
        data.geom_xmat[env] = WORLD @ state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(source, state)
        contacts.append(mjref.contacts(source, state))
    return data, contacts


def sequence(dtype, size):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder import kernel as narrowphase_plane_cylinder

    SEGMENT = narrowphase_plane_cylinder.BINDING.segment
    source = mujoco.MjModel.from_xml_string(XML)
    original = source
    original_model = loader.put_model(original)
    chip = dtype == np.float32
    if chip:
        source = mjref.round_model_f32(source)
    model = loader.put_model(source).cast(dtype)
    if chip:
        plan = contact_assemble.build(model, G=1)
        assert plan.info == (('broadphase', SEGMENT, '_contact_compact'),)
        view = _testing.resident_view(model, loader.make_data(model, size, dtype))
    order = tuple(FRAMES)
    for step in range(len(order)):
        names = [order[(step + env) % len(order)] for env in range(size)]
        data, contacts = inputs(source, model, dtype, names)
        refs64 = inputs(original, original_model, np.float64, names)[1] if chip else contacts
        launches = []
        if chip:
            for field in ('geom_xpos', 'geom_xmat'):
                _device.write(view._data, field, np.arange(size), getattr(data, field), view._recorder)
            _device._launch(model, view._data, plan.steps[0], launches)
            assert [event['nenv'] for event in launches] == [min(128, size - start) for start in range(0, size, 128)]
            assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
            got = view.read(*plan.writes)
        else:
            result = numpy_ref.run(model, data)
            got = {field: getattr(result, field) for field in numpy_ref.BINDING.writes}
        yield names[0], (source, data, names, contacts, refs64, got), launches


@harness_path()
def compare(source, data, contacts, got, rows):
    chip = data.dtype == np.float32
    replay = [metrics.replay32_source(source, data.geom_xpos[env], data.geom_xmat[env].reshape(-1, 9), contacts[env])
              for env in rows] if chip else None
    return metrics.match_contacts(source, [contacts[env] for env in rows], {key: val[rows] for key, val in got.items()},
                                  'contact_assemble', TOLS,
                                  'kernel' if chip else 'float64', data.dtype, family='plane_cylinder',
                                  params=True, replay=replay)


def measure(field, actual, expected, level='kernel'):
    floor, tol = TOLS.lookup('contact_assemble', 'contact_' + field, level)
    return metrics.check_pairs('contact_' + field, actual, expected, [0] * len(actual), floor, tol, 1)


def geometry(source, data, env, got, slots, ref):
    plane, center = data.geom_xpos[env].astype(float)
    normal, axis = data.geom_xmat[env, :, :, 2].astype(float)
    radius, half = source.geom_size[1, :2]
    dist = got['contact_dist'][env, slots].astype(float)
    points = got['contact_pos'][env, slots] + dist[:, None] * normal / 2
    axial = (points - center) @ axis
    radial = np.linalg.norm(points - center - axial[:, None] * axis, axis=1)
    results = {
        'normal': measure('frame', got['contact_frame'][env, slots, 0], np.tile(normal, (len(slots), 1))),
        'radius': measure('pos', radial, np.full_like(dist, radius)),
        'axial': measure('pos', axial, np.full_like(dist, -np.copysign(half, axis @ normal))),
        'distance': measure('dist', dist, (points - plane) @ normal),
        'deepest': measure('dist', [dist.min()], [ref['dist'].min()]),
    }
    for field in ('includemargin', 'friction', 'solref', 'solreffriction', 'solimp'):
        results[field] = measure(field, got['contact_' + field][env, slots], ref[field])
    for label, result in results.items():
        assert result.ok, (env, label, result.line())
    return {label: float(result.err / result.tol) for label, result in results.items()}


def check(source, data, names, contacts, refs64, got):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    ties, ordinary = {}, []
    level = 'kernel' if data.dtype == np.float32 else 'float64'
    for field in contact_assemble.BINDING.writes:
        assert got[field].shape == getattr(data, field).shape and np.isfinite(got[field]).all(), field
    assert not got['flags'].any() and not got['overflow_count'].any()
    active = got['contact_dist'] < got['contact_includemargin']
    generated = got['cand_dist'] < 0
    np.testing.assert_array_equal(got['ncon'], active.sum(axis=1))
    np.testing.assert_array_equal(got['contact_cand'][~active], -1)
    for prefix, mask in [('cand_', generated), ('contact_', active)]:
        for field in ('dist', 'pos', 'frame'):
            np.testing.assert_array_equal(got[prefix + field][~mask], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
    for env, name in enumerate(names):
        owners = FRAMES[name][2]
        ref = contacts[env]
        assert len(ref['dist']) == len(refs64[env]['dist']) == len(owners)
        delta = measure('pos', ref['pos'], refs64[env]['pos'])
        tied = level == 'kernel' and not delta.ok
        assert np.flatnonzero(generated[env]).tolist() == owners
        assert np.flatnonzero(active[env]).tolist() == owners
        np.testing.assert_array_equal(got['pair_hit'][env], bool(owners))
        np.testing.assert_array_equal(got['broadphase_geom'][env, 0], [0, 1] if owners else [-1, -1])
        np.testing.assert_array_equal(got['contact_geom'][env], np.tile([0, 1], (4, 1)))
        np.testing.assert_array_equal(got['contact_dim'][env], source.geom_condim[1])
        origins = got['contact_cand'][env, owners].tolist()
        assert origins == owners or (tied and origins == [0, 3, 2] and owners == [0, 2, 3]), 'candidate identity'
        for slot, owner in zip(owners, origins, strict=True):
            for field in ('dist', 'pos', 'frame'):
                np.testing.assert_array_equal(got['contact_' + field][env, slot], got['cand_' + field][env, owner])
        if tied:
            ties[env] = dict(frame=list(FRAMES).index(name) + 1, c_position_ratio=float(delta.err / delta.tol),
                             geometry=geometry(source, data, env, got, owners, ref))
        else:
            ordinary.append(env)
            for field in ('dist', 'pos', 'frame'):
                result = measure(field, got['contact_' + field][env, owners], ref[field], level)
                assert result.ok, (env, name, result.line())
    assert len({item['frame'] for item in ties.values()}) <= 2
    match = compare(source, data, contacts, got, ordinary) if ordinary else None
    results = match.results if match else []
    for result in results:
        assert result.ok, result.line()
    return dict(ties=ties, ordinary=ordinary, replay=match.replay if match else [],
                results=[result.line() for result in results])


@pytest.fixture(scope='module')
def traces():
    return {dtype: {name: frame for name, frame, _ in sequence(dtype, 1)} for dtype in (np.float64, np.float32)}


@pytest.mark.parametrize('name', FRAMES)
def test_transition(traces, name):
    for trace in traces.values():
        check(*trace[name])


@pytest.mark.parametrize('size', [7, 129])
def test_asynchronous(size):
    counts = np.zeros(size, dtype=int)
    for _, frame, _ in sequence(np.float32, size):
        counts[list(check(*frame)['ties'])] += 1
    assert np.all((counts > 0) & (counts <= 2))


def test_tie_frames(traces, capsys):
    tied = [index for index, frame in enumerate(traces[np.float32].values(), 1) if check(*frame)['ties']]
    assert 0 < len(tied) <= 2


def test_equal_depth_permutation(traces):
    frame = traces[np.float32]['near_parallel']
    assert check(*frame)['ties']
    got = frame[-1]
    assert got['contact_dist'][0, 2] == got['contact_dist'][0, 3] < 0
    swapped = {key: value[:, [0, 1, 3, 2]] if key.startswith('contact_') else value for key, value in got.items()}
    check(*frame[:-1], swapped)


@pytest.mark.parametrize('fault', ['missing', 'revived', 'identity', 'candidate'])
def test_reject_fault(traces, fault):
    trace = traces[np.float32]
    frame = trace['clear' if fault == 'revived' else 'full']
    assert not check(*frame)['ties']
    broken = {key: value.copy() for key, value in trace['full'][-1].items()}
    if fault == 'missing':
        broken['contact_dist'][0, 3] = CONTACT_INACTIVE_DIST
        broken['contact_cand'][0, 3] = -1
        broken['ncon'][0] -= 1
        for field in ('pos', 'frame'):
            broken['contact_' + field][0, 3] = 0
    elif fault == 'identity':
        broken['contact_cand'][0, 2:] = [3, 2]
    elif fault == 'candidate':
        for key in ('cand_pos', 'contact_pos'):
            broken[key][0, 2:] = broken[key][0, [3, 2]]
    with pytest.raises(AssertionError):
        check(*frame[:-1], broken)


@pytest.mark.parametrize('fault', ['radius', 'axial', 'normal', 'distance', 'deepest'])
def test_reject_tie_fault(traces, fault):
    frame = traces[np.float32]['near_parallel']
    assert check(*frame)['ties']
    data = frame[1]
    normal, axis = data.geom_xmat[0, :, :, 2]
    broken = {key: value.copy() for key, value in frame[-1].items()}
    for prefix in ('cand_', 'contact_'):
        if fault == 'normal':
            broken[prefix + 'frame'][0, 0, 0] *= -1
        elif fault == 'radius':
            broken[prefix + 'pos'][0, 0] += .1 * data.geom_xmat[0, 1, :, 0]
        elif fault == 'axial':
            broken[prefix + 'pos'][0, 0] += .01 * axis
        elif fault == 'distance':
            broken[prefix + 'dist'][0, 0] -= .01
            broken[prefix + 'pos'][0, 0] += .005 * normal
    if fault == 'deepest':
        refs = [dict(frame[3][0], dist=frame[3][0]['dist'] - .01)]
        frame = (*frame[:3], refs, *frame[4:])
    with pytest.raises(AssertionError, match=fault):
        check(*frame[:-1], broken)


def test_cross_environment():
    _, frame, _ = next(sequence(np.float32, 10))
    check(*frame)
    swapped = {key: value.copy() for key, value in frame[-1].items()}
    for value in swapped.values():
        value[[0, 9]] = value[[9, 0]]
    with pytest.raises(AssertionError):
        check(*frame[:-1], swapped)
