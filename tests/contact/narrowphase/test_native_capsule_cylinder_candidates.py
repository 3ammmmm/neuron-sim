"""Replay native CCD witnesses through the fused five-slot write, before compaction."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.contact.narrowphase.test_native_capsule_cylinder_pair import _compare, _scene
from tests.contact.narrowphase.test_native_capsule_cylinder import SEGMENT, WITNESSES


@pytest.mark.simulator
def test_resident_tiles():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_candidates as device

    cx = _conv.Context(2)
    poses = (cx.temp(6, 3), cx.temp(6, 9))
    tables = tuple(cx.temp(19, cols) for cols in (1, 3, 9))
    before = cx.live
    device.emit(cx, *(tile.rows(2, 2) for tile in poses), ((.1, .3), (.2, .4)),
                *(tile.rows(3, 12) for tile in tables), (4, 5), multiccd=False)
    assert cx.live == before and not cx.instructions['DMA']
    for tile in (*poses, *tables):
        cx.release(tile)
    assert cx.live == 0


def _check(outputs, seeds, cases, start):
    from tests.support import kernel_contract_checks as _testing

    capacity = seeds[0].shape[2]
    outside = np.r_[0:start, start + 5:capacity]
    local = []
    for output, seed in zip(outputs, seeds, strict=True):
        assert output.shape == seed.shape and output.dtype == seed.dtype
        np.testing.assert_array_equal(output[:, :, outside], seed[:, :, outside])
        local.append(output[:, :, start:start + 5].reshape(-1, 5, output.shape[-1]))
    dist, pos, frame = local
    valid = dist[:, :, 0] != CONTACT_INACTIVE_DIST
    counts = np.array([len(case[3][0]) for case in cases])
    np.testing.assert_array_equal(valid.sum(axis=1), counts)
    _testing.assert_kernel_fields(SEGMENT, 'primitives', {'cand_valid': valid},
                                  {'cand_valid': np.arange(5) < counts[:, None]})
    for field, fill in zip(local, (CONTACT_INACTIVE_DIST, 0., 0.), strict=True):
        np.testing.assert_array_equal(field[~valid], fill)
    errors = np.zeros(3)
    for env, case in enumerate(cases):
        mask = valid[env]
        actual = (dist[env, mask, 0], pos[env, mask], frame[env, mask])
        reference, numpy_ref, alternatives = case[3], case[4], case[6]
        errors = np.maximum(errors, _compare(actual, reference, 'kernel', alternatives))
        _compare(actual, numpy_ref, 'kernel', (reference, *alternatives) if alternatives else ())
    return errors


@pytest.mark.simulator
@pytest.mark.parametrize('level', [1, pytest.param(2, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
@pytest.mark.parametrize('indices,poses,nenv,start', [
    ((0,), ('public',), 1, 1),
    ((1, 2), ('public', 'separated'), 7, 3),
    ((3,), ('public', 'deep', 'side_tie', 'diameter', 'separated'), 129, 5),
    ((4, 5), ('public', 'separated'), 7, 2),
], ids=['first-missing', '6-13', 'mixed', '11-8'])
def test_candidates(level, indices, poses, nenv, start, tmp_path):
    from neuron_sim.contact.narrowphase import native_capsule_cylinder_candidates as device
    from tests.support.mujoco_reference.kernel_compare import SimWatch

    specs = [(WITNESSES[idx], pose) for idx in indices for pose in poses]
    for witness, pose in specs:
        _scene(witness, pose, np.float64)
    scenes = [_scene(witness, pose, np.float32) for witness, pose in specs]
    padding = _scene(specs[0][0], 'separated', np.float32)
    group = (nenv + 127) // 128
    capacity = start + 8
    cases = [scenes[idx % len(scenes)] if idx < nenv else padding for idx in range(128 * group)]
    for scene in [*scenes, padding]:
        np.testing.assert_array_equal(scene[2], scenes[0][2])
        assert scene[5] == scenes[0][5]
    with SimWatch(str(Path(device.__file__).resolve().parents[3])) if level == 1 else nullcontext() as watch:
        kernel = device.build(G=group, geom_size=scenes[0][2], capacity=capacity, interval=(start, 5), **scenes[0][5])
        geom = [np.stack([case[idx] for case in cases]).reshape(shape) for idx, shape in enumerate(kernel.shapes[:2])]
        seeds = [(-1 - np.arange(np.prod(shape), dtype=np.float32)).reshape(shape) for shape in kernel.shapes[2:]]
        if level == 1:
            outputs = kernel.simulate_batch(*geom, *seeds)
    if level == 1:
        assert watch.sim_calls == 1
        for check in watch.verdict():
            assert check.ok, check.line()
    else:
        from tests.support import compiled

        neff, outputs = compiled.compile_trn2(kernel.function, *geom, *seeds, artifacts_dir=str(tmp_path),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    _check(outputs, seeds, cases, start)
