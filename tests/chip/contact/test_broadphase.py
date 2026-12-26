"""Broadphase on trn2, with replayed inputs and independent C collision witnesses."""

import copy
import json
import mmap
import re
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.broadphase.static import tables
from neuron_sim.contact.core.broadphase import reference as numpy_ref
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.core.contact_assemble import reference as broad_narrow_handoff_reference
from tests.support import fixtures as testing
from tests.support.chip_probe import ENGINES, SIZES, Probe
from tests.contact.core.test_broadphase import _scene
from tests.contact.core.test_broadphase import packet as packet
from tests.contact.core import test_resident_pair_reentry as balls
from tests.support.cases.cases import CASES, rebuild
from tests.chip.contact.test_convex import repeat
from tests.contact.convex_ccd import test_convex_sat as sat

pytestmark = pytest.mark.chip


def resident(model, data, kernel):
    """Stage just the binding, retaining the physical int32 mask for exact checks."""
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    runtime, _ = _device._runtime()
    state = _device.DeviceData(data.nenv, data.dtype, {}, {}, {})
    for name in (*kernel.reads, *kernel.writes):
        array = getattr(data, name)
        if name in kernel.writes:
            array = np.full(array.shape, -2, np.int32)
        state.fields[name] = (array.shape[1:], array.dtype)
        state.tensors[name] = [runtime.NrtpyTensor.from_numpy(batch, name, core_id=0)
                               for batch in np.split(array, data.nenv // 128)]
    return _testing.resident_view(model, state)


def check_mask(model, data, actual, expected):
    """Report signed filter gaps (positive means rejected) before failing."""
    assert actual.dtype == np.int32 and actual.shape == expected.shape
    rows, slots = np.nonzero(actual != expected)
    if not rows.size:
        return []
    model = model.cast(data.dtype)
    pairs, plane, hfield, margin, radius = tables(model)
    first, second = pairs[slots].T
    delta = data.geom_xpos[rows, second] - data.geom_xpos[rows, first]
    distance = np.sum(delta * data.geom_xmat[rows, first, :, 2], axis=-1)
    center = data.geom_xpos + numpy_ref._matvec3(data.geom_xmat, model.geom_aabb[:, :3])
    extent = numpy_ref._matvec3(abs(data.geom_xmat), model.geom_aabb[:, 3:])
    span = extent[rows, first] + extent[rows, second] + margin[slots, None]
    box_gap = np.max(abs(center[rows, second] - center[rows, first]) - span, axis=-1)
    sphere_gap = np.linalg.vector_norm(delta, axis=-1) - radius[slots]
    gaps = np.where(plane[slots], distance - (model.geom_rbound[second] + margin[slots]),
                    np.where(hfield[slots], box_gap, np.maximum(box_gap, sphere_gap)))
    details = np.column_stack((rows, slots, first, second, actual[rows, slots], expected[rows, slots], gaps))
    raise AssertionError(f'pair_hit mismatch (env, slot, geom1, geom2, actual, expected, gap): {details.tolist()}')


def benchmark(name, fixed=None):
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from tests.support import kernel_contract_checks as _testing

    runs = {}
    for size in SIZES:
        model, data = _testing.fixture('broadphase', name, size, 104)
        expected = numpy_ref.run(model, data)
        if not runs:
            probe = Probe(broadphase.build(model))
        probe.view = resident(model, data, probe.kernel)
        batches = size // 128
        assert len(probe.launch()) == batches
        first = probe.read()
        gaps = check_mask(model, data, first[0], expected.pair_hit)
        assert len(probe.launch()) == batches
        for field, before, after in zip(probe.kernel.writes, first, probe.read(), strict=True):
            assert np.isfinite(after).all() and before.tobytes() == after.tobytes(), field
            np.testing.assert_array_equal(after, getattr(expected, field), err_msg=field)
        runs[str(size)] = dict(launches_per_step=batches, mask_count=expected.pair_hit.size,
                               mask_mismatches=len(gaps), mismatch_gaps=gaps)
        if fixed is not None:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            runs[str(size)].update(launches=len(times), median_launch_us=launch, fixed_us=fixed,
                                   fixed_fraction=fixed / launch, us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


def test_reject_nonbinary_mask():
    sphere = '<geom size=".5"/>'
    model, data = _scene(sphere, sphere, [(1, 0, 0)])
    with pytest.raises(AssertionError, match=r'pair_hit mismatch.*2\.0, 1\.0, 0\.0'):
        check_mask(model, data, np.array([[2]], np.int32), numpy_ref.run(model, data).pair_hit)


def test_sphere_boundary():
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from tests.support import kernel_contract_checks as _testing

    sphere = '<geom size=".5"/>'
    model, data = _scene(sphere, sphere, [(1, 0, 0), (1, 3 / 8192, 0), (1, 4 / 8192, 0)])
    got = _testing._outputs(model, data, broadphase.build(model), device='trn')
    np.testing.assert_array_equal(got['pair_hit'], [[1], [1], [0]])
    np.testing.assert_array_equal(got['broadphase_geom'], [[[0, 1]], [[0, 1]], [[-1, -1]]])


READS = ('geom_xpos', 'geom_xmat')
WRITES = ('pair_hit', 'broadphase_geom')
SCENE = '''<mujoco><worldbody>
  <geom name="left" size=".125" pos="-.75 0 0"/>
  <geom name="right" size=".125" pos=".75 0 0" margin=".0625" gap=".0625"/>
  <body><freejoint/><geom name="probe" type="box" size="1 .125 .125"/></body>
</worldbody></mujoco>'''
SEED = 1264


@pytest.fixture(scope='module')
def scene():
    mjm = mujoco.MjModel.from_xml_string(SCENE)
    return mjm, loader.put_model(mjm)


def poses(mjm, model, xpos, angle=None):
    source = mujoco.MjData(mjm)
    count = len(xpos)
    if angle is None:
        quat = np.random.default_rng(SEED).standard_normal((count, 4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    else:
        half = np.broadcast_to(angle, (count,)) / 2
        quat = np.column_stack((np.cos(half), np.zeros((count, 2)), np.sin(half)))
    data = loader.make_data(model, count, np.float64)
    position = np.empty_like(data.geom_xpos)
    matrix = np.empty_like(data.geom_xmat)
    for row in range(count):
        source.qpos[0] = xpos[row]
        source.qpos[3:] = quat[row]
        mujoco.mj_kinematics(mjm, source)
        position[row] = source.geom_xpos
        matrix[row] = source.geom_xmat.reshape(-1, 3, 3)
    return data.replace(geom_xpos=position, geom_xmat=matrix)


def rounded(model, data):
    return loader.make_data(model, data.nenv, np.float32).replace(
        **{name: getattr(data, name).astype(np.float32) for name in READS})


def c_reference(mjm, pairs, data):
    """Centered spheres/boxes only. C exposes contacts, not its candidate mask."""
    model = copy.copy(mjm)
    for field in ('geom_size', 'geom_aabb', 'geom_rbound', 'geom_margin', 'geom_gap'):
        values = getattr(model, field)
        values[:] = values.astype(data.dtype).astype(np.float64)
    assert not model.geom_aabb[:, :3].any() and not model.npair
    source = mujoco.MjData(model)
    probe = model.geom('probe').id
    extent = np.empty((model.ngeom, 3))
    hits = np.empty((data.nenv, len(pairs)), bool)
    ties = np.zeros_like(hits)
    contacts = []
    margins = model.geom_margin + model.geom_gap
    for row in range(data.nenv):
        position = data.geom_xpos[row].astype(np.float64)
        matrix = data.geom_xmat[row].reshape(-1, 9).astype(np.float64)
        source.qpos[:3] = position[probe]
        mujoco.mju_mat2Quat(source.qpos[3:], matrix[probe])
        mujoco.mj_kinematics(model, source)
        source.geom_xpos[:] = position
        source.geom_xmat[:] = matrix
        mujoco.mj_collision(model, source)
        contacts.append(source.contact.geom.copy())
        for geom in range(model.ngeom):
            mujoco.mju_mulMatVec3(extent[geom], abs(matrix[geom]), model.geom_aabb[geom, 3:])
        for slot, (first, second) in enumerate(pairs):
            margin = margins[first] + margins[second]
            radius = model.geom_rbound[first] + model.geom_rbound[second]
            limits = np.r_[extent[first] + extent[second], radius] + margin
            distance = mujoco.mju_dist3(position[first], position[second])
            gaps = np.r_[abs(position[first] - position[second]), distance] - limits
            hits[row, slot] = np.all(gaps <= 0)
            if data.dtype == np.float32:
                band = 16 * np.finfo(np.float32).eps * abs(limits)
                ties[row, slot] = np.all(gaps <= band) and np.any(abs(gaps) <= band)
    return hits, ties, contacts


def reference(mjm, model, data):
    pairs = make_contact_layout(model).pair_geom
    hits, ties, contacts = c_reference(mjm, pairs, data)
    expected = numpy_ref.run(model, data)
    np.testing.assert_array_equal(expected.pair_hit[~ties], hits[~ties])
    np.testing.assert_array_equal(expected.broadphase_geom, np.where(expected.pair_hit[..., None], pairs, -1))
    if data.dtype == np.float64:
        check_contacts(mjm, contacts, {'broadphase_geom': expected.broadphase_geom})
    return expected, contacts, ties


def check_contacts(mjm, contacts, actual):
    from tests.support.mujoco_reference import metrics

    results = metrics.check_broadphase(mjm, contacts, actual)
    assert all(result.ok for result in results), results


def launch(model, view):
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    kernel = broadphase.build(model, G=1)
    assert contact_assemble._stages(model)[0] is broadphase
    assert (kernel.reads, kernel.writes) == (READS, WRITES)
    state = view._data
    state.written.clear()
    assert launcher.run_segment(model, state, 'broadphase', device='trn') is state
    record = launcher.last_run()
    assert record['executed'] == 'chip' and record['kernel'] == ops.label('broadphase', 'kernel')
    assert state.written == set(WRITES)
    batches = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [(item['kernel'], item['executed'], item['nenv']) for item in record['launches']] == [
        ('broadphase', 'chip', count) for count in batches]
    actual = {name: np.concatenate([tensor.numpy() for tensor in state.tensors[name]])[:state.nenv]
              for name in WRITES}
    assert all(value.dtype == np.int32 for value in actual.values())
    return actual


def check(mjm, actual, ref):
    expected, contacts, ties = ref
    testing.assert_fields(actual, {name: getattr(expected, name) for name in WRITES}, 'broadphase')
    check_contacts(mjm, contacts, actual)
    return dict(pair_hit=actual['pair_hit'].tolist(), broadphase_geom=actual['broadphase_geom'].tolist(),
                c_contacts=[row.tolist() for row in contacts], tied_slots=np.argwhere(ties).tolist())


def replay(mjm, model, data, view=None):
    from tests.support import kernel_contract_checks as _testing

    assert data.dtype == np.float64
    reference(mjm, model, data)
    data = rounded(model, data)
    ref = reference(mjm, model, data)
    if view is None:
        view = _testing.resident_view(model, data)
    else:
        for name in READS:
            view._store(name, np.arange(data.nenv), getattr(data, name))
    frame = check(mjm, launch(model, view), ref)
    for name, value in view.read(*READS).items():
        np.testing.assert_array_equal(value, getattr(data, name))
    return frame


def test_reject_stale_aabb(scene):
    from tests.support import kernel_contract_checks as _testing

    mjm, model = scene
    previous = rounded(model, poses(mjm, model, np.zeros(129), 0.))
    current = rounded(model, poses(mjm, model, np.zeros(129), np.pi / 2))
    view = _testing.resident_view(model, previous)
    check(mjm, launch(model, view), reference(mjm, model, previous))
    view._store('geom_xpos', np.arange(current.nenv), current.geom_xpos)
    stale = launch(model, view)
    with pytest.raises(AssertionError, match='pair_hit'):
        check(mjm, stale, reference(mjm, model, current))


LINK = broad_narrow_handoff_reference.BINDING.writes[:2]
POSE = broad_narrow_handoff_reference.BINDING.reads[:2]
STEPS = ('enter', 'exit', 'reenter', 'exchange')


class Route:
    """Star layouts only: feed a remote center to the static leaf on an invalid record."""

    @staticmethod
    def emit(cx, model):
        pairs = make_contact_layout(model).pair_geom
        assert np.all(pairs[:, 0] == 0) and len(set(pairs[:, 1])) == len(pairs)
        for index, pair in enumerate(pairs):
            valid = cx.binary('copy', cx.fields['pair_hit'].rows(index, 1))
            for side, geom in enumerate(pair):
                value = cx.binary('copy', cx.fields['broadphase_geom'].rows(index, 1).cols(side))
                cx.issue('offset', value, value, -float(geom))
                cx.issue('abs', value, value)
                cx.issue('le', value, value, 0.)
                cx.issue('mul', valid, valid, value)
                cx.release(value)
            center = cx.fields['geom_xpos'].rows(int(pair[1]), 1)
            for axis in range(3):
                routed = cx.select(valid, center.cols(axis), 2. if axis == 2 else 0.)
                cx.issue('copy', center.cols(axis), routed)
                cx.release(routed)
            cx.release(valid)


class ExecutionTrace:
    def __init__(self, session):
        self.session = session
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.session, name)

    def execute(self, model, inputs, outputs):
        self.calls.append((tuple(inputs.values()), tuple(outputs.values())))
        return self.session.execute(model, inputs, outputs)


class Pipeline:
    def __init__(self, model, data):
        from neuron_sim.runtime import device as _device
        from tests.support import kernel_contract_checks as _testing
        from neuron_sim.contact.core.contact_assemble import kernel as assembly

        self.model = model
        front, leaf, compact = assembly._stages(model)
        assert front.BINDING.writes == LINK and front.BINDING.reads == POSE
        self.front = assembly._part(model, 1, (front,), POSE, LINK, None)
        reads = (*POSE, *LINK, *assembly.BINDING.reads[2:])
        self.back = assembly._part(model, 1, (Route, leaf, compact), reads, assembly.BINDING.writes[2:], None)
        self.view = _testing.resident_view(model, data)
        self.state = self.view._data
        for name in assembly.BINDING.reads[2:]:
            for batch in range(len(self.state.tensors[name])):
                _device._input(self.state, name, batch)
        self.runs = []

    def run(self, data, fault=None, other=None):
        from neuron_sim.runtime import device as _device
        from neuron_sim.contact.core.contact_assemble import kernel as assembly

        state = self.state
        for name in POSE:
            _device.write(state, name, np.arange(data.nenv), getattr(data, name), self.view._recorder)
        runtime, session = _device._runtime()
        trace = ExecutionTrace(session)

        def forbidden(*args, **kwargs):
            pytest.fail('host transfer during handoff')

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(_device, '_runtime', lambda: (runtime, trace))
            monkeypatch.setattr(runtime.NrtpyTensor, 'numpy', forbidden)
            monkeypatch.setattr(runtime.NrtpyTensor, 'from_numpy', forbidden)
            self._launch(trace, fault, other)
        result = data.replace(**self.view.read(*assembly.BINDING.writes))
        self.runs[-1].update(hits=int(result.pair_hit.sum()), contacts=int(result.ncon.sum()),
                             tail_geom=result.broadphase_geom[-1].tolist(),
                             tail_sources=result.contact_cand[-1].tolist())
        return result

    def _launch(self, trace, fault, other):
        from neuron_sim.runtime import conv as _conv, device as _device

        state = self.state
        log = _device._LaunchLog()
        transfers = dict(bytes_in=0, uploads=0)
        if fault == 'previous':
            previous = {name: state.tensors[name] for name in LINK}
            for name in LINK:
                state.tensors[name] = [None] * len(previous[name])
        _device._launch(self.model, state, self.front, log, transfers)
        produced = {name: state.tensors[name] for name in LINK}
        if fault == 'previous':
            state.tensors.update(previous)
        elif fault and other is None:
            for name in LINK if fault == 'swap' else (fault,):
                state.tensors[name] = produced[name][::-1]
        consumer = self if other is None else other
        _device._launch(consumer.model, state, consumer.back, log, transfers)
        sizes = [min(state.nenv - start, 128) for start in range(0, state.nenv, 128)]
        assert len(trace.calls) == 2 * len(sizes)
        consumed = []
        for batch in range(len(sizes)):
            outputs = trace.calls[batch][1]
            inputs = trace.calls[batch + len(sizes)][0]
            for name in LINK:
                source = produced[name][batch].tensor_ref
                target = state.tensors[name][batch].tensor_ref
                assert sum(ref is source for ref in outputs) == sum(ref is target for ref in inputs) == 1
                consumed.append((name, batch, source is target))
        state.tensors.update(produced)
        assert all(same for _, _, same in consumed) == (fault is None or other is not None)
        assert transfers == dict(bytes_in=0, uploads=0)
        expected = [(kernel, size) for kernel in (self.front, consumer.back) for size in sizes]
        for event, alloc, (kernel, size) in zip(log, log.allocations, expected, strict=True):
            assert (event['executed'], event['kernel'], event['nenv']) == ('chip', kernel.segment, size)
            assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
            assert alloc == dict(kernel=kernel.segment, nenv=size, sbuf_allocated=kernel.sbuf_allocated)
        self.runs.append(dict(fault=fault, seconds=[event['seconds'] for event in log], consumed=consumed,
                              uploads=transfers['uploads']))
        launches = [dict(alloc, executed=event['executed'], sbuf_peak=event['sbuf_peak'],
                         instructions=event['instructions'])
                    for event, alloc in zip(log, log.allocations, strict=True)]
        if len(self.runs) == 1:
            self.launches = launches
        elif launches != self.launches:
            self.runs[-1]['launches'] = launches

    def report(self):
        return dict(launches=self.launches, frames=self.runs)


def _candidates(model, data, table):
    from tests.support.mujoco_reference import metrics
    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    layout = make_contact_layout(model)
    expected = broadphase.run(model, data)
    np.testing.assert_array_equal(data.pair_hit, expected.pair_hit)
    np.testing.assert_array_equal(data.broadphase_geom, expected.broadphase_geom)
    centers = data.geom_xpos.copy()
    centers[:, layout.pair_geom[:, 1]] = np.where(expected.pair_hit[..., None],
                                                  centers[:, layout.pair_geom[:, 1]], [0., 0., 2.])
    reference = broad_narrow_handoff_reference.run(model, data.replace(geom_xpos=centers))
    ratios = []
    for field in assembly.BINDING.writes[2:5]:
        bounds = table.lookup('narrowphase_' + layout.families[0].name, field, 'kernel')
        check = metrics.check_array(field, getattr(data, field), getattr(reference, field), *bounds, np.float32)
        assert check.ok, 'routed candidate: ' + check.line()
        ratios.append(float(check.err / check.tol))
    return max(ratios)


def _sphere(size, table):
    from tests.support.mujoco_reference import mjref

    frames = []
    for dtype in (np.float64, np.float32):
        scene = balls._scene()
        if dtype == np.float32:
            scene = mjref.round_model_f32(scene)
        model = loader.put_model(scene).cast(dtype)
        data = loader.make_data(model, size, dtype)
        data = data.replace(geom_xmat=np.broadcast_to(np.eye(3, dtype=dtype), data.geom_xmat.shape).copy())
        if dtype == np.float32:
            pipe = Pipeline(model, data)
        dropped = np.zeros(size, dtype=int)
        for step, centers in enumerate(balls._positions(size)):
            if size == 129:
                centers[48, 0] = [.375 - 2.**-30, 0., 0.]
                centers[49, 0] = 0.
                centers[-1] = np.diag([.75, .25 if step != 1 else .75, 0.])[:2]
            if step == 2:
                expanded = centers.copy()
            if step == 3:
                centers = expanded[:, ::-1].copy()
            contacts, replay, hit = balls._reference(scene, centers, dtype)
            if size == 129:
                assert bool(contacts[48]['active'].any()) == (dtype == np.float64)
            dropped += [max(0, int(record['active'].sum()) - 1) for record in contacts]
            positions = np.zeros_like(data.geom_xpos)
            positions[:, 1:] = centers
            data = data.replace(geom_xpos=positions)
            data = broad_narrow_handoff_reference.run(model, data) if dtype == np.float64 else pipe.run(data)
            frame = (scene, model, table, data, contacts, replay, hit, dropped.copy())
            balls._check(*frame)
            if dtype == np.float32:
                pipe.runs[-1]['max_kernel_ratio'] = _candidates(model, data, table)
                frames.append(frame)
    return frames, pipe


@pytest.fixture(scope='module')
def table():
    from tests.support.mujoco_reference import metrics

    yield metrics.Tolerances.load()


@pytest.fixture(scope='module', params=[1, 7, 129])
def trace(request, table):
    return _sphere(request.param, table)


@pytest.mark.parametrize('step', range(4), ids=STEPS)
def test_sphere(trace, step):
    frames, _ = trace
    data = frames[step][3]
    np.testing.assert_array_equal(data.pair_hit[0], [[1, 0], [0, 0], [1, 0], [0, 1]][step])
    if data.nenv > 1:
        assert data.pair_hit[:128].any() and not data.pair_hit[:128].all()
    if step == 3:
        np.testing.assert_array_equal(data.pair_hit, frames[2][3].pair_hit[:, ::-1])
        assert data.contact_cand[0, 0] == 1
    if data.nenv == 129:
        assert data.ncon[-1] == (step != 1)


def _single(scene, state, dtype, table):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from neuron_sim.contact.core.contact_assemble import kernel as assembly

    mujoco.mj_collision(scene, state)
    record = mjref.contacts(scene, state)
    assert record['active'].any()
    model = loader.put_model(scene).cast(dtype)
    data = loader.make_data(model, 1, dtype).replace(
        geom_xpos=state.geom_xpos[None].astype(dtype), geom_xmat=state.geom_xmat.reshape(1, -1, 3, 3).astype(dtype))
    pipe = None
    if dtype == np.float32:
        pipe = Pipeline(model, data)
        data = pipe.run(data)
        pipe.runs[-1]['max_kernel_ratio'] = _candidates(model, data, table)
    else:
        data = broad_narrow_handoff_reference.run(model, data)
    replay = [metrics.replay32_source(scene, state.geom_xpos.copy(), state.geom_xmat.copy(), record)]
    got = {field: getattr(data, field) for field in assembly.BINDING.writes}
    matched = metrics.match_contacts(scene, [record], got, 'contact_assemble', table, data.dtype.name,
                                     dtype, params=True, pointwise=True, replay=replay)
    for result in matched.results:
        assert result.ok, result.line()
    layout = make_contact_layout(model)
    pairs = layout.pair_geom
    np.testing.assert_array_equal(data.broadphase_geom, np.where(data.pair_hit[..., None], pairs, -1))
    valid = data.cand_dist[0] < 0
    np.testing.assert_array_equal(data.contact_cand[0], np.where(valid, np.arange(len(valid)), -1))
    assert data.ncon[0] == valid.sum() == record['active'].sum()
    assert set(matched.slot_to_mj[0]) == set(np.flatnonzero(valid))
    for slot, index in matched.slot_to_mj[0].items():
        pair = slot // (layout.ncand // layout.npair)
        assert data.pair_hit[0, pair]
        np.testing.assert_array_equal(data.broadphase_geom[0, pair], record['geom'][index])
        for field in ('dist', 'pos', 'frame'):
            np.testing.assert_array_equal(got['contact_' + field][0, slot], got['cand_' + field][0, slot])
    return pipe, data


def _humanoid(recipe, table):
    from tests.support.mujoco_reference import mjref

    original, source = rebuild(recipe)
    for dtype in (np.float64, np.float32):
        scene = original if dtype == np.float64 else mjref.round_model_f32(original)
        state = mujoco.MjData(scene)
        state.qpos[:] = source.qpos.astype(dtype)
        mujoco.mj_kinematics(scene, state)
        state.geom_xpos[:] = source.geom_xpos.astype(dtype)
        state.geom_xmat[:] = source.geom_xmat.astype(dtype)
        pipe, data = _single(scene, state, dtype, table)
        assert data.pair_hit.any() and not data.pair_hit.all()
    return pipe.report()


HUMANOID = [recipe for recipe in CASES if recipe.xml.startswith('humanoid/')]


@pytest.mark.parametrize('recipe', HUMANOID, ids=lambda recipe: recipe.label())
def test_active_humanoid(recipe, table):
    _humanoid(recipe, table)


def _reject(frames, pipe, fault):
    _, model, table, clean, *_ = frames[2]
    _candidates(model, clean, table)
    if fault == 'previous':
        pipe.run(frames[1][3])
    wrong = pipe.run(clean, fault)
    np.testing.assert_array_equal(wrong.pair_hit, clean.pair_hit)
    np.testing.assert_array_equal(wrong.broadphase_geom, clean.broadphase_geom)
    assert clean.ncon[-1] == 1 and wrong.ncon[-1] == 0
    with pytest.raises(AssertionError, match='routed candidate'):
        _candidates(model, wrong, table)


@pytest.fixture(scope='module')
def tail(table):
    return _sphere(129, table)


@pytest.mark.parametrize('fault', ['previous', 'swap', *LINK])
def test_wrong_hbm_input(tail, fault):
    _reject(*tail, fault)


def test_other_tied_source(tail):
    scene, model, table, data, *reference = tail[0][2]
    other = 1 - data.contact_cand[4, 0]
    assert data.cand_dist[4, 0] == data.cand_dist[4, 1] < 0
    changes = {name: getattr(data, name).copy() for name in
               ('contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')}
    changes['contact_cand'][4, 0] = other
    changes['contact_geom'][4, 0] = data.broadphase_geom[4, other]
    for field in ('dist', 'pos', 'frame'):
        changes['contact_' + field][4, 0] = getattr(data, 'cand_' + field)[4, other]
    balls._check(scene, model, table, data.replace(**changes), *reference)


def _exchange(table):
    from tests.support.mujoco_reference import mjref

    pipelines = []
    for first in ('left', 'right'):
        original = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
          <geom name="base" size=".25" contype="1" conaffinity="2"/>
          <body pos=".25 0 0"><freejoint/><geom name="left" size=".125" contype="2" conaffinity="1"/></body>
          <body pos="0 .3125 0"><freejoint/><geom name="right" size=".125" contype="2" conaffinity="1"/></body>
          </worldbody><contact><pair geom1="base" geom2="{first}"/></contact></mujoco>''')
        for dtype in (np.float64, np.float32):
            scene = original if dtype == np.float64 else mjref.round_model_f32(original)
            state = mujoco.MjData(scene)
            mujoco.mj_kinematics(scene, state)
            pipe, data = _single(scene, state, dtype, table)
            if dtype == np.float32:
                pipelines.append(pipe)
            assert data.pair_hit.all() and data.ncon[0] == 2
            assert data.broadphase_geom[0, 0, 1] == scene.geom(first).id
            np.testing.assert_array_equal(data.contact_cand, [[0, 1]])
            np.testing.assert_array_equal(data.contact_geom, data.broadphase_geom)
    normal, reversed_ids = pipelines
    wrong = reversed_ids.run(data, 'opposite_layout', normal)
    assert wrong.pair_hit.all() and wrong.ncon[0] == 0
    with pytest.raises(AssertionError, match='routed candidate'):
        _candidates(reversed_ids.model, wrong, table)
    return [pipe.report() for pipe in pipelines]


def test_exchanged_pair_table(table):
    _exchange(table)


NARROW_CONVEX2_MODELS = {'narrowphase_box_box': 'boxstack', 'narrowphase_convex_convex': 'convex'}
INLINE = ('emit_sat_box_box', 'emit_sat_gaussmap')


def segment_resources(folder):
    path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as report:
        start = report.find(b'"blocks":')
        assert start > 0
        header = report[:start].decode()
        allocations, _ = json.JSONDecoder().raw_decode(header.split('"allocations":', 1)[1].lstrip())
        engines_in_blocks = re.compile(rb'"engine"\s*:\s*"([^"]+)"')
        counts = Counter(match[1].decode() for match in engines_in_blocks.finditer(report, start))
        assert sum(counts.values()) == sum(1 for _ in re.compile(rb'"opcode"\s*:').finditer(report, start))
    engines = dict(ENGINES, ALL='ALL')
    assert not counts.keys() - engines.keys(), counts
    intervals = []
    unlocated = 0
    for allocation in allocations:
        locations = allocation.get('memorylocations', ())
        unlocated += not locations
        for location in locations:
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                start = location['addr']
                intervals.append((start, start + location['dims'][1]))
    used = end = 0
    for start, stop in sorted(intervals):
        used += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(instructions={label: counts[key] for key, label in engines.items()},
                allocations_without_location=unlocated, sbuf_bytes_per_partition=used,
                neff_bytes=(folder / 'kernel.neff').stat().st_size)


@lru_cache(maxsize=10)
def sat_probe(specs, operations, group, fields):
    from neuron_sim.runtime import conv as _conv

    function, context = sat.probe(specs, operations, group)
    shape = (128, group, sum(rows * width for rows, width in specs))
    writes = tuple(f'output_{index}' for index in range(len(fields)))
    return Probe(_conv.Kernel('_convex_sat', ('data',), writes, group, context.instructions,
                              context.slot_bytes, function, (shape,)))


def bind_sat(probe, rows, fields):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    count = len(rows)
    group = probe.kernel.G
    assert count % 128 == 0 and rows.shape[1] == group
    runtime, _ = _device._runtime()
    # rows are partition rows (count, G, width): partition p holds environments p * G .. p * G + G - 1,
    # staged as count * G environment rows under envs_per_partition=G.
    state = _device.DeviceData(count * group, np.float32, {}, {}, {}, envs_per_partition=group)
    for name, shape, field in zip(probe.kernel.writes, probe.shapes, fields, strict=True):
        assert shape[:2] == (128, group), (name, shape)
        state.fields[name] = (shape[2:], np.dtype(np.int32 if field is None else np.float32))
        state.tensors[name] = [None] * (count // 128)
    environments = rows.reshape(count * group, *rows.shape[2:])
    state.fields['data'] = (environments.shape[1:], environments.dtype)
    state.tensors['data'] = [runtime.NrtpyTensor.from_numpy(np.ascontiguousarray(chunk), 'data', core_id=0)
                             for chunk in np.split(environments, count // 128)]
    probe.view = _testing.resident_view(probe, state)


def check_sat(cases, group=1):
    from tests.support import kernel_contract_checks as _testing

    arrays, expected, fields = (tuple(item for case in cases.values() for item in case[index]) for index in range(3))
    size = len(arrays[0])
    probe = sat_probe(tuple(value.shape[1:] for value in arrays), tuple(cases), group, fields)
    packed = np.concatenate([value.reshape(size, -1) for value in arrays], axis=1).astype('f')
    count = (size + 128 * group - 1) // (128 * group) * 128
    rows = np.resize(packed, (count, group, packed.shape[1]))
    bind_sat(probe, rows, fields)
    probe.launch()
    first = probe.read()
    probe.launch()
    for value, again, want, field in zip(first, probe.read(), expected, fields, strict=True):
        assert value.tobytes() == again.tobytes()
        got = value.reshape(-1, *want.shape[1:])[:size]
        if field is None:
            assert got.dtype == np.int32
            np.testing.assert_array_equal(got, want)
        else:
            np.testing.assert_array_equal(np.isneginf(got), np.isneginf(want))
            live = ~np.isneginf(want)
            assert np.isfinite(got[live]).all()
            _testing.assert_kernel_fields('narrowphase_box_box', '*', {field: got[live]}, {field: want[live]})
    if size < count * group:
        rows.reshape(count * group, -1)[size:] = 0
        bind_sat(probe, rows, fields)
        probe.launch()
        for value, changed in zip(first, probe.read(), strict=True):
            valid = value.reshape(count * group, -1)[:size]
            assert valid.tobytes() == changed.reshape(count * group, -1)[:size].tobytes()
    return probe


@pytest.mark.parametrize('case,size,group', [('tie', 1, 1), ('rotated', 1, 1), ('edge', 7, 1),
                                             ('mixed', 129, 1), ('mixed', 129, 4), ('coincident', 128, 1),
                                             ('division', 1, 1)])
def test_box(case, size, group):
    check_sat({'box': sat.boxes(size, case)}, group)


@pytest.mark.parametrize('case', ['face', 'edge', 'separated', 'padded', 'random', 'mesh_tetra', 'no_edge'])
def test_gauss(case):
    check_sat({'gauss': sat.hulls(case, 128 if case == 'random' else 7)})


@pytest.mark.parametrize('group', [1, 4])
def test_combined(group):
    size = 128 if group == 1 else 129
    check_sat({'box': sat.combined_boxes(size), 'gauss': sat.hulls('edge', size)}, group)


def test_face_chain(monkeypatch):
    monkeypatch.setattr(sat, 'kernel_check', check_sat)
    sat.test_face_chain_across_blocks()


def test_capacity():
    sat.test_capacity()


def narrow_convex2_benchmark(name, fixed=None):
    from tests.support import kernel_contract_checks as _testing

    runs = {}
    for size in SIZES:
        if name in INLINE:
            cases = {'box': sat.combined_boxes(size)} if name == INLINE[0] else {'gauss': sat.hulls('edge', size)}
            probe = check_sat(cases)
            batches = [1]
        else:
            module = _testing._module(name)
            model, data = _testing.fixture(name, NARROW_CONVEX2_MODELS[name], size, 0)
            data = broadphase.run(model, data)
            if not runs:
                kernel = module.build(model)
                assert kernel.output_names == kernel.writes
                with patch('tests.support.chip_probe.resources', segment_resources):
                    probe = Probe(replace(kernel, input_names=tuple('initial_' + key for key in kernel.input_names)))
                pair_tables = module.tables(model.cast(np.float32))
                if name == 'narrowphase_box_box':
                    batches = [len(pair_tables)]
                    assert module.build(model, batch_pairs=len(pair_tables)).sbuf_peak == kernel.sbuf_peak
                else:
                    batches = [1 for table in pair_tables for _ in table[0]]
            inputs = [getattr(data, key) for key in kernel.input_names]
            outputs = [np.zeros_like(getattr(data, key)) for key in kernel.writes]
            repeat(probe, size, inputs, outputs)
        launches = size // 128
        run = runs[str(size)] = dict(launches_per_step=launches)
        if fixed is not None:
            steps = [probe.launch() for _ in range(1000 // launches)]
            times = [duration for step in steps for duration in step]
            run.update(launches=len(times), median_launch_us=median(times), fixed_us=fixed,
                       fixed_fraction=fixed / median(times), us_per_env_step=median(map(sum, steps)) / size)
    allocated = getattr(probe.kernel, 'sbuf_allocated', None)
    if allocated is not None:
        probe.stats['sbuf_allocated'] = allocated
    return dict(probe.stats, runs=runs, pairs_per_batch=batches)
