"""Replay the native capsule-cylinder reference before any candidate writes, with only geometric kernel inputs.
"""

from contextlib import nullcontext
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.capsule_cylinder_contacts import capsule_cylinder_contacts
from tests.contact.narrowphase.test_native_capsule_cylinder import SEGMENT, WITNESSES


@lru_cache
def _scene(witness, pose, dtype):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    group, env, pair = witness
    xml, = mjref.model_files('primitives')
    case = runner.build_case(segments.get(SEGMENT), 'primitives', xml, nenv=1, seed=0, group=group,
                             first=1000 * group + env)
    model, state = case.mjm_e, case.inputs[0]
    capsule, cylinder = pair
    cyl_mat = state.geom_xmat[cylinder].reshape(3, 3)
    ball, extent = model.geom_size[capsule, :2]
    radius, half = model.geom_size[cylinder, :2]
    if pose == 'separated':
        state.geom_xpos[pair[0], 2] += 2.
    elif pose == 'diameter':
        state.geom_xpos[capsule] = state.geom_xpos[cylinder] + cyl_mat[:, 2] * (half + .7 * ball)
        state.geom_xmat[capsule] = cyl_mat[:, (1, 2, 0)].ravel()
    elif pose == 'deep':
        state.geom_xpos[capsule] = state.geom_xpos[cylinder] + cyl_mat @ [0., .2 * radius, half + extent - .35 * ball]
        state.geom_xmat[capsule] = cyl_mat.ravel()
    elif pose == 'side_tie':
        state.geom_xmat[[capsule, cylinder]] = np.eye(3).ravel()
        state.geom_xpos[capsule] = state.geom_xpos[cylinder] + [radius + .8 * ball, 0., 0.]
    for field in (model.geom_size, model.geom_rbound, state.geom_xpos, state.geom_xmat):
        field[:] = field.astype(dtype)
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    mujoco.mj_collision(model, state)
    hit = np.all(state.contact.geom == pair, axis=1)
    assert hit.sum() == {'public': 2, 'separated': 0, 'diameter': 2, 'deep': 1, 'side_tie': 1}[pose]
    reference = tuple(getattr(state.contact, name)[hit].copy() for name in ('dist', 'pos', 'frame'))
    ids = list(pair)
    pos, mat, size = (arr[ids].astype(dtype) for arr in (state.geom_xpos, state.geom_xmat, model.geom_size))
    static = loader.put_model(model).cast(dtype)
    (_, start, _), = make_contact_layout(static).candidates[(*sorted(pair), 3)]
    params = make_contact_params(static)
    margin = float(params.margin[start] + params.gap[start])
    assert not model.opt.disableflags & (mujoco.mjtDisableBit.mjDSBL_NATIVECCD | mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    options = dict(ccd_tolerance=model.opt.ccd_tolerance, ccd_iterations=model.opt.ccd_iterations, margin=margin)
    mask, *raw = capsule_cylinder_contacts(*(item for idx in range(2) for item in
                                             (pos[None, idx], mat[None, idx].reshape(1, 3, 3), size[idx])), **options)
    numpy_ref = tuple(arr[0, mask[0]].reshape(field.shape) for arr, field in zip(raw, reference, strict=True))
    alternatives = []
    if pose == 'side_tie' and dtype == np.float32:
        for ends in ((-1, -1), (1, -1), (-1, 1)):
            for geom, sign in zip(ids, ends, strict=True):
                state.geom_xmat[geom] = np.diag([1, sign, sign]).ravel()
            mujoco.mj_collision(model, state)
            hit = np.all(state.contact.geom == pair, axis=1)
            assert hit.sum() == 1
            alternatives.append(tuple(getattr(state.contact, name)[hit].copy() for name in ('dist', 'pos', 'frame')))
    _compare(numpy_ref, reference, dtype, alternatives)
    return pos, mat, size, reference, numpy_ref, options, alternatives


def _compare(actual, reference, tier, alternatives=()):
    """Accept one complete legal manifold with a bijection on its records."""
    count = len(reference[0])
    assert len(actual[0]) == count
    if not count:
        return np.zeros(3)
    names = ('cand_dist', 'cand_pos', 'cand_frame')
    failures = []
    for manifold in (reference, *alternatives):
        assert len(manifold[0]) == count
        want = dict(zip(names, manifold, strict=True))
        for order in permutations(range(count)):
            got = {name: val[list(order)] for name, val in zip(names, actual, strict=True)}
            try:
                if tier == 'kernel':
                    from tests.support import kernel_contract_checks as _testing

                    _testing.assert_kernel_fields(SEGMENT, 'primitives', got,
                                                  {name: val.astype(np.float32) for name, val in want.items()})
                    testing.assert_fields(got, want, SEGMENT, 'primitives', np.float32)
                else:
                    testing.assert_fields(got, want, SEGMENT, 'primitives', tier)
            except AssertionError as failure:
                failures.append(str(failure))
            else:
                return np.array([np.abs(got[name] - want[name]).max() for name in names])
    pytest.fail('no complete matching manifold: ' + '; '.join(failures))


@pytest.mark.simulator
def test_caller_owns_tiles():
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as device
    from neuron_sim.runtime import conv as _conv

    scene = _scene(WITNESSES[0], 'public', np.float32)
    cx = _conv.Context(2)
    pos, mat = cx.temp(5, 3), cx.temp(5, 9)
    before = cx.live
    outputs = device.emit(cx, pos.rows(1, 2), mat.rows(1, 2), scene[2], **scene[5])
    assert cx.live == before + 4 * cx.G * 2 * 14 and not cx.instructions['DMA']
    for tile in (*outputs, pos, mat):
        cx.release(tile)
    assert not cx.live


@pytest.mark.simulator
def test_epa_iterations_are_capped(monkeypatch):
    """The EPA polytope holds at most 1000 expansion steps, MuJoCo's EPA cap, as in the sibling cylinder pairs.

    A larger ccd_iterations emits the same tiles and the same EPA loop as 1000, so it does not change the
    contacts. The cap does not keep the polytope inside SBUF: its tiles grow by about 0.47 KB per step and lane,
    so 1000 steps need about 476 KB of a 208 KB partition even at G=1, and the emitter refuses them with a
    CapacityError. The shapes are therefore compared with the capacity check lifted.
    """
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as device
    from neuron_sim.runtime import conv as _conv

    scene = _scene(WITNESSES[0], 'public', np.float32)

    def emitted(iterations):
        cx = _conv.Context(1)
        pos, mat = cx.temp(2, 3), cx.temp(2, 9)
        device.emit(cx, pos, mat, scene[2], **dict(scene[5], ccd_iterations=iterations))
        return cx.shapes

    with pytest.raises(_conv.CapacityError):
        emitted(1000)
    monkeypatch.setattr(_conv, 'CAPACITY', 2**30)
    assert emitted(5000) == emitted(1000)


@pytest.mark.simulator
@pytest.mark.parametrize('level', [pytest.param(1, id='nki'), pytest.param(2, marks=pytest.mark.compiled, id='bir')])
@pytest.mark.parametrize('indices,poses,nenv', [((0,), ('public',), 1), ((0,), ('separated',), 7),
                                              ((0,), ('public', 'separated', 'diameter', 'deep', 'side_tie'), 129),
                                              ((1, 2), ('public', 'separated'), 7), ((3,), ('public', 'separated'), 7),
                                              ((4, 5), ('public', 'separated'), 7)],
                         ids=['recovered', 'separated', 'mixed', '6-13', '11-13', '11-8'])
def test_public_pair(level, indices, poses, nenv, tmp_path):
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as device
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import SimWatch

    scenes = [(WITNESSES[idx], pose) for idx in indices for pose in poses]
    cases = [_scene(witness, pose, np.float32) for witness, pose in scenes]
    padding = _scene(scenes[0][0], 'separated', np.float32)
    for witness, pose in scenes:
        _scene(witness, pose, np.float64)
    for case in cases:
        np.testing.assert_array_equal(case[2], cases[0][2])
        assert case[5] == cases[0][5]
    group = (nenv + 127) // 128
    with SimWatch(str(Path(device.__file__).resolve().parents[3])) if level == 1 else nullcontext() as watch:
        kernel = device.build(G=group, geom_size=cases[0][2], **cases[0][5])
        inputs = [np.empty(shape, np.float32) for shape in kernel.shapes]
        for arg, index in zip(inputs, (0, 1), strict=True):
            rows = arg.reshape(-1, *arg.shape[2:])
            rows[:] = padding[index]
            for case_id, case in enumerate(cases):
                rows[case_id:nenv:len(cases)] = case[index]
        if level == 1:
            result = kernel.simulate_batch(*inputs)
    if level == 1:
        assert watch.sim_calls == 1
        for check in watch.verdict():
            assert check.ok, check.line()
    else:
        from tests.support import compiled

        neff, result = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    valid, dist, pos, frame = (field.reshape(-1, 2, field.shape[-1]) for field in result)
    assert valid.dtype == np.int32
    errors = np.zeros(3)
    for env in range(len(valid)):
        case = cases[env % len(cases)] if env < nenv else padding
        expected = (np.arange(2) < len(case[3][0])).astype(np.int32)[:, None]
        _testing.assert_kernel_fields(SEGMENT, 'primitives', {'cand_valid': valid[env]}, {'cand_valid': expected})
        mask = valid[env, :, 0].astype(bool)
        for field in (dist, pos, frame):
            np.testing.assert_array_equal(field[env, ~mask], 0.)
        actual = dist[env, mask, 0], pos[env, mask], frame[env, mask]
        errors = np.maximum(errors, _compare(actual, case[3], 'kernel', case[6]))
        _compare(actual, case[4], 'kernel', [case[3], *case[6]] if case[6] else ())
