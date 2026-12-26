import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import reference as numpy_ref
from tests.support.segment_chip_measure import harness_path, metrics, mjref

pytestmark = pytest.mark.chip

XML = '''<mujoco><worldbody>
  <geom type="plane" size="2 2 .1"/>
  <body><freejoint/><geom type="capsule" size=".125 .25"/></body>
</worldbody></mujoco>'''
FRAMES = {
    'parallel': (.0625, 0, (0, 1)),
    'tilted': (.0625, .16, (0, 1)),
    'flipped': (.0625, .16 + np.pi, (0, 1)),
    'positive': (.125, .42, (0,)),
    'negative': (.125, -.42, (1,)),
    'single_flip': (.125, -.42 + np.pi, (0,)),
    'separated': (.5, -.15, ()),
    'restored': (.05, -.21, (0, 1)),
    'tangent': (.125, 0, ()),
    'parallel_again': (.09375, 0, (0, 1)),
}


def inputs(source, model, dtype, names):
    data = loader.make_data(model, len(names), dtype)
    contacts = []
    state = mujoco.MjData(source)
    for env, name in enumerate(names):
        height, tilt, _ = FRAMES[name]
        half = np.pi / 4 + tilt / 2
        quat = (np.cos(half), 0, np.sin(half), 0) if tilt else (.5, .5, .5, .5)
        state.qpos[:] = np.asarray((.125 + env / 256, -.25, height, *quat), dtype=dtype)
        mujoco.mj_fwdPosition(source, state)
        data.geom_xpos[env] = state.geom_xpos
        data.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = data.geom_xpos[env]
        state.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(source, state)
        contacts.append(mjref.contacts(source, state))
    return data, contacts


def endpoints(source, data):
    radius, length = source.geom_size[1, :2].astype(data.dtype)
    center = data.geom_xpos[:, 1]
    offset = data.geom_xmat[:, 1, :, 2] * length
    ends = np.stack((center + offset, center - offset), axis=1)
    dist = ends[:, :, 2] - radius
    pos = ends.copy()
    pos[:, :, 2] = dist / 2
    return ends, dist, pos


def identify(ends, radius, pos, frame, dist):
    center = pos + frame.reshape(3, 3)[0] * (radius + dist / 2)
    return int(np.argmin(np.linalg.norm(ends - center, axis=1)))


@harness_path()
def check(source, data, contacts, got):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel

    SEGMENT = kernel.BINDING.segment
    chip = data.dtype == np.float32
    replay = [metrics.replay32_source(source, data.geom_xpos[env], data.geom_xmat[env].reshape(-1, 9), ref)
              for env, ref in enumerate(contacts)] if chip else None
    match = metrics.match_contacts(source, contacts, got, SEGMENT, metrics.Tolerances.load(),
                                   'kernel' if chip else 'float64', data.dtype, family='plane_capsule',
                                   replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    assert set(got) == set(kernel.BINDING.writes)
    for name, value in got.items():
        assert value.shape == getattr(data, name).shape and np.isfinite(value).all(), name
    assert not got['flags'].any() and not got['overflow_count'].any()
    ends, dist, pos = endpoints(source, data)
    if chip:
        _testing.assert_kernel_fields(SEGMENT, 'capsule_flip', got, dict(cand_dist=dist, cand_pos=pos))
    else:
        testing.assert_fields(got, dict(cand_dist=dist, cand_pos=pos), SEGMENT)
    active = got['contact_dist'] < got['contact_includemargin']
    np.testing.assert_array_equal(got['cand_dist'] < 0, dist < 0)
    np.testing.assert_array_equal(got['ncon'], active.sum(axis=1))
    assert np.all(got['contact_cand'][~active] == -1)
    owners = []
    radius = source.geom_size[1, 0]
    for env, mapping in enumerate(match.slot_to_mj):
        ref = contacts[env]
        assert set(mapping) == set(np.flatnonzero(active[env]))
        assert set(mapping.values()) == set(np.flatnonzero(ref['active']))
        seen = []
        for slot, index in mapping.items():
            expected = identify(ends[env], radius, ref['pos'][index], ref['frame'][index], ref['dist'][index])
            owner = identify(ends[env], radius, got['contact_pos'][env, slot], got['contact_frame'][env, slot],
                             got['contact_dist'][env, slot])
            assert owner == expected == got['contact_cand'][env, slot], 'endpoint identity'
            for field in ('pos', 'dist', 'frame'):
                np.testing.assert_array_equal(got['contact_' + field][env, slot], got['cand_' + field][env, owner])
            seen.append(owner)
        assert sorted(seen) == np.flatnonzero(dist[env] < 0).tolist()
        owners.append(sorted(seen))
    return dict(owners=owners, replay_pairs=len(match.replay),
                max_error_ratio=max((float(result.err / result.tol) for result in match.results if result.tol > 0),
                                    default=0.),
                max_scaled_error={result.field: float(result.err) for result in match.results})


def sequence(dtype, size):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.narrowphase.narrowphase_plane_capsule import kernel

    source = mujoco.MjModel.from_xml_string(XML)
    chip = dtype == np.float32
    if chip:
        source = mjref.round_model_f32(source)
    model = loader.put_model(source).cast(dtype)
    if chip:
        built = kernel.build(model, G=1)
        view = _testing.resident_view(model, loader.make_data(model, size, dtype))
    order = tuple(FRAMES)
    for stage, name in enumerate(order):
        names = [order[(stage + env) % len(order)] for env in range(size)]
        data, contacts = inputs(source, model, dtype, names)
        launches = []
        if chip:
            for field in ('geom_xpos', 'geom_xmat'):
                _device.write(view._data, field, np.arange(size), getattr(data, field), view._recorder)
            _device._launch(model, view._data, built, launches)
            assert len(launches) == (size + 127) // 128
            assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
            got = view.read(*built.writes)
        else:
            result = numpy_ref.run(model, data)
            got = {field: getattr(result, field) for field in kernel.BINDING.writes}
        yield name, (source, data, contacts, got), launches


@pytest.fixture(scope='module')
def traces():
    return [{name: frame for name, frame, _ in sequence(dtype, 1)} for dtype in (np.float64, np.float32)]


@pytest.mark.parametrize('name', FRAMES)
def test_frame(traces, name):
    for trace in traces:
        assert check(*trace[name])['owners'] == [list(FRAMES[name][2])]


@pytest.mark.parametrize('size', [7, 129])
def test_tail_batch(size):
    for _, frame, _ in sequence(np.float32, size):
        check(*frame)


def test_equal_depth_order(traces):
    for trace in traces:
        source, data, contacts, got = trace['parallel']
        assert got['contact_dist'][0, 0] == got['contact_dist'][0, 1] < 0
        swapped = {name: value[:, ::-1] if name.startswith('contact_') else value for name, value in got.items()}
        assert check(source, data, contacts, swapped)['owners'] == [[0, 1]]


@pytest.mark.parametrize('fault', ['missing', 'depth', 'previous', 'identity'])
def test_reject_fault(traces, fault):
    for trace in traces:
        source, data, contacts, got = trace['flipped']
        check(source, data, contacts, got)
        broken = {name: value.copy() for name, value in got.items()}
        if fault == 'missing':
            broken['contact_dist'][0, 0] = 1
            broken['contact_cand'][0, 0] = -1
            broken['ncon'][0] -= 1
        elif fault == 'depth':
            assert np.ptp(got['contact_dist']) > 0
            broken['contact_dist'][:] = got['contact_dist'][:, ::-1]
        elif fault == 'previous':
            broken = trace['tilted'][-1]
        else:
            broken['contact_cand'][:] = got['contact_cand'][:, ::-1]
        with pytest.raises(AssertionError):
            check(source, data, contacts, broken)
