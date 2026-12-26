from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.core.mesh import make_convex
from tests.contact.hfield import test_hfield_sphere_second_pair

SEGMENT = 'narrowphase_hfield_sphere'
CENTERS = ((2.75, -.3, -.125), (5.25, .25, .12), (5., .5, .12))
SECOND_SLOTS = ((2,), (13,), (12, 13))


def states(mjm, dtype, count, touching):
    from neuron_sim.contact.hfield import hfield_sphere_mixed_ranges as mixed

    refs = []
    for xpos, ypos, zpos in CENTERS[:count]:
        data = mujoco.MjData(mjm)
        data.qpos[:3] = np.asarray((-3.5, -.5, .1), dtype)
        data.qpos[7:10] = np.asarray((xpos, ypos, zpos if touching else 1.5), dtype)
        mujoco.mj_kinematics(mjm, data)
        mujoco.mj_collision(mjm, data)
        refs.append(data)
    return refs, tuple(np.asarray([getattr(ref, key) for ref in refs], dtype) for key in mixed.BINDING.reads)


def device(model, poses, count, folder):
    import nki

    from neuron_sim.contact.hfield import hfield_sphere_mixed_ranges as mixed
    from tests.support import kernel_contract_checks as _testing

    group = (count + 127) // 128
    lanes = np.arange(128 * group) % count % len(poses[0])

    def build():
        kernel = mixed.build(model, group)
        return kernel.function, tuple(field[lanes].reshape(shape) for field, shape in
                                      zip(poses, kernel.shapes, strict=True))

    if folder is None:
        with _testing.simulator_only():
            function, args = build()
            outputs = nki.simulate(function)(*args)
    else:
        function, args = build()
        from tests.support.compiled import compile_trn2
        neff, outputs = compile_trn2(function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    shape = (len(lanes), 14)
    return {name: value.reshape(*shape, *tail)[:count] for name, value, tail in
            zip(mixed.BINDING.writes, outputs, ((), (), (3,), (3, 3)), strict=True)}


def check_slots(got, refs, poses, model, layout, params, touching, dtype):
    count = len(got['cand_dist'])
    valid = np.zeros((count, layout.ncand), bool)
    slots_by_pose = [(1, *slots) if touching else (1,) for slots in SECOND_SLOTS[:len(refs)]]
    for index, slots in enumerate(slots_by_pose):
        valid[index::len(refs), slots] = True
    np.testing.assert_array_equal(got['cand_dist'] != CONTACT_INACTIVE_DIST, valid)
    for key in ('cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(got[key][~valid], 0)
    wrong = layout.ncand // layout.npair
    assert wrong == 7 and got['cand_dist'][0, wrong] == CONTACT_INACTIVE_DIST
    assert (got['cand_dist'][0, 2] < 0) == touching
    for env in range(count):
        index = env % len(refs)
        for slot, contact in zip(slots_by_pose[index], refs[index].contact, strict=True):
            test_hfield_sphere_second_pair.check_record(got, params, env, slot, contact, dtype,
                                                        tied_center=poses[0][index, 3] if slot == 2 else None,
                                                        radius=model.geom_size[3, 0])
    return valid


@pytest.mark.parametrize('level,count', [pytest.param('float64', 3, marks=pytest.mark.simulator),
                                         pytest.param('nki', 1, marks=pytest.mark.simulator),
                                         pytest.param('nki', 129, marks=pytest.mark.simulator),
                                         pytest.param('trn2', 1, marks=pytest.mark.compiled),
                                         pytest.param('trn2', 129, marks=pytest.mark.compiled)])
def test_second_pair(level, count, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    dtype = np.float64 if level == 'float64' else np.float32
    mjm, model = test_hfield_sphere_second_pair.scene(dtype)
    hfields = make_convex(model).hfields
    layout = test_hfield_sphere_second_pair.prism_layout(model, hfields)
    monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
    params = contact_params.make_contact_params(model)
    for touching in (False, True):
        refs, poses = states(mjm, dtype, count, touching)
        numpy_ref = test_hfield_sphere_second_pair.write_candidates(model, layout, hfields, poses[0],
                                                                    poses[1].reshape(len(refs), -1, 3, 3), dtype)
        if level == 'float64':
            got = numpy_ref
            check_slots(got, refs, poses, model, layout, params, touching, dtype)
        else:
            got = device(model, poses, count, tmp_path / str(touching) if level == 'trn2' else None)
            bits = got.pop('valid')
            valid = check_slots(got, refs, poses, model, layout, params, touching, dtype)
            np.testing.assert_array_equal(bits, valid.astype(np.float32), strict=True)
            indices = np.arange(count) % len(refs)
            want = {key: field[indices] for key, field in numpy_ref.items()}
            if touching:
                tied = (indices == 0) & (got['cand_frame'][:, 2, 0, 2] * want['cand_frame'][:, 2, 0, 2] < 0)
                want['cand_pos'][tied, 2, 2] = -.25 - want['cand_pos'][tied, 2, 2]
                want['cand_frame'][tied, 2, :, 2] *= -1
                want['cand_frame'][tied, 2, 2, :] *= -1
            _testing.assert_kernel_fields(SEGMENT, '*', got, want)
        if not touching:
            first = {key: field[:, :2].copy() for key, field in got.items()}
        else:
            for key, field in first.items():
                np.testing.assert_array_equal(got[key][:, :2], field, strict=True)
