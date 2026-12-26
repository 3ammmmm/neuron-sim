"""Standalone BINDING checks followed by independent MuJoCo manifold checks.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.narrowphase.narrowphase_sdf.static import CAND
from neuron_sim.contact.core.contact_compact.reference import compact
from tests.contact.narrowphase.test_native_capsule_cylinder_pair import _scene as public_scene
from tests.contact.narrowphase.test_native_capsule_cylinder import WITNESSES
from tests.contact.core.test_narrowphase_sdf_reference import CASES, FIELDS, _cap_points, _exercise, _scene

LEGACY = ('sphere_ellipsoid', 'capsule_cylinder', 'cylinder_cylinder')


def _cases(family, legacy, dtype):
    model, states = _scene(family, dtype, legacy, True, -1)
    if family == 'capsule_cylinder' and not legacy:
        for state, pose in zip(states, ('public', 'separated'), strict=True):
            pos, mat, sizes, reference, _, options, _ = public_scene(WITNESSES[0], pose, dtype)
            model.geom_size[[2, 1]] = sizes
            model.geom_rbound[[2, 1]] = (sum(sizes[0, :2]), np.linalg.norm(sizes[1, :2]))
            model.opt.ccd_iterations = options['ccd_iterations']
            model.opt.ccd_tolerance = options['ccd_tolerance']
            state.geom_xpos[[2, 1]] = pos
            state.geom_xmat[[2, 1]] = mat
            mujoco.mj_collision(model, state)
            assert state.ncon == len(reference[0])
    return model, states


def _inputs(model, group, states):
    from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch

    data = loader.make_data(model, len(states), np.float32)
    data.geom_xpos[:] = np.stack([state.geom_xpos for state in states])
    data.geom_xmat[:] = np.stack([state.geom_xmat for state in states]).reshape(data.geom_xmat.shape)
    data.pair_hit[:] = True
    if 'pair_hit' in dispatch.BINDINGS[group.name].writes:
        data.pair_hit[:, group.pairs] = False
    for name in CAND:
        table = getattr(data, name)
        table[:] = 7 + np.arange(table.size).reshape(table.shape)
    data.overflow_count[:] = 3
    data.flags[:] = 1
    return data


def _run(model, data, family, level, tmp_path):
    from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
    from neuron_sim.runtime import conv as _conv
    from tests.support.mujoco_reference.kernel_compare import SimWatch

    groups = (data.nenv + 127) // 128
    if level == 1:
        with SimWatch(str(Path(dispatch.__file__).resolve().parents[3])) as watch:
            kernel = dispatch.build(model, groups, family=family)
            result = kernel.simulate(data)
        assert watch.sim_calls == 1
        for check in watch.verdict():
            assert check.ok, check.line()
    else:
        from tests.support import compiled

        kernel = dispatch.build(model, groups, family=family)
        args, = kernel.batches(data)
        neff, results = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        outputs = {}
        for name, field in zip(kernel.writes, results, strict=True):
            host = getattr(data, name)
            outputs[name] = field.reshape(128 * groups, *host.shape[1:])[:data.nenv].astype(host.dtype, copy=False)
        result = data.replace(**outputs)
    binding = ops.locate('narrowphase_' + family, 'static').BINDING
    assert (kernel.segment, kernel.reads, kernel.writes) == (binding.segment, binding.reads, binding.writes)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    return result


def _side_reflection(state, normal):
    """The plane containing both parallel axes fixes each cylinder and the EPA face score."""
    from tests.support.mujoco_reference import metrics

    first, second = state.contact.geom[0]
    axis, other = state.geom_xmat[[first, second], 2::3]
    np.testing.assert_array_equal(axis, other)
    origin = state.geom_xpos[first]
    perpendicular = np.cross(axis, state.geom_xpos[second] - origin)
    perpendicular /= np.linalg.norm(perpendicular)
    mirror = np.eye(3) - 2 * np.outer(perpendicular, perpendicular)
    contact = state.contact[0]
    reflected = mirror @ contact.frame[:3]
    if np.linalg.norm(normal - reflected) >= np.linalg.norm(normal - contact.frame[:3]):
        return None
    return origin + mirror @ (contact.pos - origin), metrics.make_frame(reflected)


def _check(mjm, states, model, data, group, actual, legacy):
    from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    binding = dispatch.BINDINGS[group.name]
    key = segments.tolerance_key(segments.get(binding.segment), mjm=mjm)
    numpy_ref = run_segment(model, data, binding.segment, device='reference')
    got = {name: getattr(actual, name) for name in binding.writes}
    want = {name: getattr(numpy_ref, name).copy() for name in binding.writes}
    slots = group.slots
    for name in CAND:
        for outside in (slice(None, slots.start), slice(slots.stop, None)):
            np.testing.assert_array_equal(got[name][:, outside], getattr(data, name)[:, outside])
    cap = group.name == 'cylinder_cylinder' and not legacy
    mirrors = {}
    if cap:
        for env, state in enumerate(states):
            if state.ncon == 4:
                expected = _cap_points(state.contact.pos, got['cand_pos'][env, slots], mjm.geom_size[1, 0])
                indices = np.argmin(np.linalg.norm(got['cand_pos'][env, slots, None] - expected, axis=-1), axis=1)
                want['cand_pos'][env, slots] = expected[indices]
            elif state.ncon == 1:
                alternate = _side_reflection(state, got['cand_frame'][env, slots.start, 0])
                if alternate is not None:
                    position, frame = mirrors[env] = alternate
                    want['cand_dist'][env, slots.start] = state.contact.dist[0]
                    want['cand_pos'][env, slots.start] = position
                    want['cand_frame'][env, slots.start] = frame.reshape(3, 3)
    _testing.assert_kernel_fields(key, 'primitives', got, want)
    if group.name == 'capsule_cylinder' and not legacy:
        assert np.count_nonzero(actual.cand_dist[0, slots] < CONTACT_INACTIVE_DIST) == 2
    packed = actual if 'ncon' in binding.writes else compact(model.cast(np.float32), actual)
    np.testing.assert_array_equal(packed.ncon, (packed.contact_cand >= 0).sum(axis=1))
    records = {'contact_' + name: getattr(packed, 'contact_' + name) for name in (*FIELDS, 'geom', 'includemargin')}
    expected = [mjref.contacts(mjm, state) for state in states]
    for env, reference in enumerate(expected):
        if cap and len(reference['pos']) == 4:
            positions = packed.contact_pos[env, packed.contact_cand[env] >= 0]
            reference['pos'] = _cap_points(reference['pos'], positions, mjm.geom_size[1, 0])
        elif env in mirrors:
            position, frame = mirrors[env]
            reference.update(pos=position[None], frame=frame[None])
    match = metrics.match_contacts(mjm, expected, records, key, metrics.Tolerances.load(), 'kernel', np.float32,
                                   pointwise=True)
    failures = [item.line() for item in match.results if not item.ok]
    assert not failures, '\n'.join(failures)


@pytest.mark.simulator
@pytest.mark.parametrize('family', CASES)
@pytest.mark.parametrize('nenv', [1, 3, 129])
@pytest.mark.parametrize('level', [pytest.param(1, id='nki'), pytest.param(2, marks=pytest.mark.compiled, id='bir')])
def test_native(tmp_path, level, nenv, family):
    _verify(tmp_path, level, nenv, family, False)


@pytest.mark.simulator
@pytest.mark.parametrize('family', LEGACY)
@pytest.mark.parametrize('level', [pytest.param(1, id='nki'), pytest.param(2, marks=pytest.mark.compiled, id='bir')])
def test_legacy(tmp_path, level, family):
    _verify(tmp_path, level, 3, family, True)


def _verify(tmp_path, level, nenv, family, legacy):
    mjm, examples = _cases(family, legacy, np.float32)
    states = [examples[index % len(examples)] for index in range(nenv)]
    model = loader.put_model(mjm)
    group = next(item for item in make_contact_layout(model).families if item.name == family)
    data = _inputs(model, group, states)
    actual = _run(model, data, family, level, tmp_path)
    _check(mjm, states, model, data, group, actual, legacy)


@pytest.mark.parametrize('family,legacy', [(name, False) for name in CASES] + [(name, True) for name in LEGACY])
def test_double(family, legacy):
    _exercise(family, np.float64, *_cases(family, legacy, np.float64))


@pytest.mark.simulator
def test_lost_candidate(monkeypatch, tmp_path):
    from neuron_sim.contact.narrowphase import capsule_cylinder_candidate_order as pair

    original = pair.emit

    def drop_first(cx, *args, **options):
        valid, *fields = original(cx, *args, **options)
        first = valid.rows(0, 1)
        cx.issue('fill', first, first, 0.)
        return valid, *fields

    monkeypatch.setattr(pair, 'emit', drop_first)
    with pytest.raises(AssertionError, match='cand_dist'):
        _verify(tmp_path, 1, 1, 'capsule_cylinder', False)
