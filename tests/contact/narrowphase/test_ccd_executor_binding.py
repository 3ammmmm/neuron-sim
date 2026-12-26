"""Exercise CCD lowerers through resident regions and the public assembly launcher."""

from functools import partial
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sdf.static import CAND
from tests.constraint.core.test_efc_jac import compile_program


def _rounded(source):
    from tests.support.mujoco_reference import mjref

    source = mjref.round_model_f32(source)
    source.opt.ccd_tolerance = np.float32(source.opt.ccd_tolerance)
    return source


def _score(source, model, data, result, segment, level):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    spec = segments.get(segment)
    key = segments.tolerance_key(spec, mjm=source)
    refs, replay = [], []
    state = mujoco.MjData(source)
    for pos, mat in zip(data.geom_xpos, data.geom_xmat, strict=True):
        state.geom_xpos[:] = pos
        state.geom_xmat[:] = mat.reshape(-1, 9)
        mujoco.mj_collision(source, state)
        refs.append(mjref.contacts(source, state))
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(source, pos, mat, refs[-1]))
    got = loader.get_data(model, result)
    if spec.contact != 'all':
        params = make_contact_params(model)
        table = {name: getattr(params, name) for name in ('geom', 'dim', 'includemargin')}
        got = runner.decode_candidates(got, table, data.nenv)
    else:
        expected = {'ncon': np.array([ref['active'].sum() for ref in refs]),
                    'flags': data.flags, 'overflow_count': data.overflow_count}
        testing.assert_fields(got, expected, segment, dtype=data.dtype)
    checks = metrics.match_contacts(source, refs, got, key, metrics.Tolerances.load(), level, data.dtype,
                                    family=spec.contact, params=spec.contact_params, pointwise=True,
                                    replay=replay or None).results
    failures = [item.line() for item in checks if not item.ok]
    assert not failures, '\n'.join(failures)


def _launch(level, tmp_path, calls):
    from neuron_sim.runtime import conv as _conv

    simulate = _conv.Kernel.simulate_batch

    def launch(leaf, *args):
        calls.append(leaf)
        assert leaf.sbuf_peak <= _conv.CAPACITY
        if level == 'float32':
            return simulate(leaf, *args)
        folder = tmp_path / str(len(calls))
        folder.mkdir()
        outputs, seconds, counts = compile_program(leaf, args, folder)
        return outputs

    return launch


def _regions(records):
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    emit = contact_assemble._emit

    def record(context, *args):
        emit(context, *args)
        records.extend((lower, sum(op[0] == 'ccd_loop' for op in ops))
                       for kind, lower, ops, _ in context.ops if kind == 'assembly_region')

    return patch.object(contact_assemble, '_emit', record)


@pytest.mark.simulator
@pytest.mark.parametrize('stage,loops', [('capsule', 4), ('cylinder', 8)])
@pytest.mark.parametrize('level', [pytest.param('kernel', marks=pytest.mark.compiled), 'float32'])
def test_primitives_part(stage, loops, level, tmp_path):
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as native
    from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import kernel as capsule
    from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder import kernel as cylinder

    stage = {'capsule': capsule, 'cylinder': cylinder}[stage]
    source = testing.model('primitives')
    states = testing.states(source, 7, seed=0)
    for index, state in enumerate(states[1:], 1):
        mujoco.mj_step(source, state, nstep=25 * index)
        states[index] = mujoco.MjData(source)
        states[index].qpos[:] = state.qpos
    poses = testing.staged(source, states, 'mj_kinematics')
    source = _rounded(source)
    model = loader.put_model(source).cast(np.float32)
    layout = make_contact_layout(model)
    assert (layout.npair, layout.ncand, layout.ncon_max, len(layout.families)) == (87, 176, 176, 18)
    data = loader.put_data(source, poses, model, np.float32)
    data = broadphase.build(model).simulate(data)
    for name in CAND:
        values = getattr(data, name)
        values[:] = np.arange(values.size).reshape(values.shape) + 10
    writes = ('pair_hit', *CAND)
    records, calls = [], []
    with _regions(records), patch.object(stage, 'emit', wraps=stage.emit) as emit:
        leaf = contact_assemble._part(model, 1, (stage,), ('geom_xpos', 'geom_xmat', *writes), writes, None)
    emit.assert_called_once()
    assert records == [(native.execute_ops, loops)]
    with patch.object(contact_assemble.ContactKernel, 'simulate_batch', _launch(level, tmp_path, calls)):
        result = leaf.simulate(data)
    assert calls == [leaf]
    np.testing.assert_array_equal(result.pair_hit, data.pair_hit)
    slots = next(entry.slots for entry in layout.families if entry.name == stage._FAMILY)
    outside = np.r_[:slots.start, slots.stop:layout.ncand]
    inactive = result.cand_dist[:, slots] >= 0
    for name, fill in zip(CAND, (CONTACT_INACTIVE_DIST, 0., 0.), strict=True):
        values = getattr(result, name)
        np.testing.assert_array_equal(values[:, outside], getattr(data, name)[:, outside])
        np.testing.assert_array_equal(values[:, slots][inactive], fill)
    _score(source, model, data, result, stage.BINDING.segment, level)


XML = """<mujoco>
  <option ccd_iterations="35" ccd_tolerance="1e-6"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body><freejoint/><geom name="cap" type="capsule" size=".0125 .02"/></body>
    <body><freejoint/><geom name="ell" type="ellipsoid" size=".03125 .02625 .02375"/></body>
    <body><freejoint/><geom name="cyl" type="cylinder" size=".015 .0225"/></body>
  </worldbody>
  <contact><pair geom1="cap" geom2="ell"/><pair geom1="ell" geom2="cyl"/></contact>
</mujoco>"""


def _poses():
    for left, right in [(1, 0), (0, 1), (1, 1), (0, 0), (1, 1), (0, 1), (1, 0)]:
        yield -.00375 if left else .0375, -.00375 if right else .0375, .12, np.eye(3)
    for gap in np.linspace(-.00625, .00625, 54):
        yield gap, gap, 0., np.eye(3)
    for angle in np.linspace(-.55, .55, 54):
        yield -.003125, -.003125, angle, np.eye(3)
    for quat in np.random.default_rng(911).standard_normal((14, 4)):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
        yield -.00375, -.00375, .12, matrix.reshape(3, 3)


def _mixed(count, dtype):
    from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import kernel as capsule
    from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder import kernel as cylinder

    source = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        source = _rounded(source)
    model = loader.put_model(source).cast(dtype)
    layout = make_contact_layout(model)
    assert (model.ngeom, layout.npair, layout.ncand, layout.ncon_max) == (3, 2, 2, 2)
    assert [entry.name for entry in layout.families] == [capsule._FAMILY, cylinder._FAMILY]
    data = loader.make_data(model, count, dtype)
    for env, (left, right, angle, rotation) in enumerate(list(_poses())[:count]):
        sine, cosine = np.sin(angle), np.cos(angle)
        tilt = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
        axis = tilt[:, 2]
        radii = source.geom_size[1]
        support = radii**2 * axis / np.linalg.norm(radii * axis)
        end = support + tilt @ [.001625, .002125, .0225 + right]
        data.geom_xpos[env] = np.array([[0, 0, -.05625 - left], [0, 0, 0], end]) @ rotation.T
        data.geom_xmat[env] = rotation, rotation, rotation @ tilt
    return source, model, data


def _check_mixed(source, model, data, result, level):
    active = result.contact_cand >= 0
    sequence = [[1, 0], [0, 1], [1, 1], [0, 0], [1, 1], [0, 1], [1, 0]]
    np.testing.assert_array_equal(active[:7], sequence[:data.nenv])
    np.testing.assert_array_equal(result.contact_cand, np.where((result.cand_dist < 0) & result.pair_hit,
                                                               np.arange(2), -1))
    _score(source, model, data, result, 'contact_assemble', level)


@pytest.mark.simulator
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mixed_reference(dtype):
    source, model, data = _mixed(129, dtype)
    result = launcher.run_segment(model, data, 'contact_assemble', device='reference')
    _check_mixed(source, model, data, result, np.dtype(dtype).name)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('level', ['float32', pytest.param('kernel', marks=pytest.mark.compiled)])
def test_mixed_launcher(count, level, tmp_path):
    from neuron_sim.contact.core.broadphase import kernel as broadphase
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as native

    source, model, data = _mixed(count, np.float32)
    reference = broadphase.build(model).simulate(data)
    records, calls = [], []
    with _regions(records), patch.object(contact_assemble.ContactKernel, 'simulate_batch',
                                        _launch(level, tmp_path, calls)):
        result = launcher.run_segment(model, data, 'contact_assemble', device='sim')
    plan = contact_assemble.build(model)
    assert plan.info == (('broadphase', 'narrowphase_capsule_ellipsoid', 'narrowphase_ellipsoid_cylinder',
                          '_contact_compact'),)
    assert calls == list(plan.steps) * ((count + 127) // 128)
    assert len(records) == 4
    assert records[1:3] == [(native.execute_ops, 1), (native.execute_ops, 2)]
    fields = ('pair_hit', 'broadphase_geom')
    testing.assert_fields({name: getattr(result, name) for name in fields},
                          {name: getattr(reference, name) for name in fields}, 'broadphase', dtype=np.float32)
    _check_mixed(source, model, data, result, level)


@pytest.mark.simulator
def test_rebuild_regions():
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
    from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import kernel as capsule
    from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder import kernel as cylinder

    _, model, _ = _mixed(7, np.float32)
    emit = dispatch.emit
    bindings = []

    def distinct(context, model, family):
        lower = partial(emit(context, model, family))
        bindings.append((family, lower))
        return lower

    for _ in range(2):
        records = []
        bindings.clear()
        with _regions(records), patch.object(dispatch, 'emit', distinct):
            contact_assemble._build(model, 1)
        assert [name for name, _ in bindings] == [capsule._FAMILY, cylinder._FAMILY]
        assert records[1:3] == [(bindings[0][1], 1), (bindings[1][1], 2)]


@pytest.mark.simulator
def test_wrong_executor():
    from neuron_sim.contact.convex_ccd.convex import kernel as _convex
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as native
    from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import kernel as capsule

    _, model, data = _mixed(7, np.float32)
    emit = capsule.emit

    def wrong(*args):
        assert emit(*args) is native.execute_ops
        return _convex.execute_ops

    with patch.object(capsule, 'emit', wrong), pytest.raises(TypeError, match='cannot unpack non-iterable NoneType'):
        launcher.run_segment(model, data, 'contact_assemble', device='sim')
