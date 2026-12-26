import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_compact.reference import compact
from tests.contact.narrowphase.test_sphere_ellipsoid_epa import _reflect_z

SEGMENT = 'narrowphase_sphere_ellipsoid'
FIELDS = ('dist', 'pos', 'frame')


def _scene(dtype, legacy, radius, axes, margin, iterations):
    flag = 'disable' if legacy else 'enable'
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option ccd_iterations="{iterations}"><flag nativeccd="{flag}" gravity="disable"/></option>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="p" type="plane" size="1 1 .01"/>
      <geom name="e" type="ellipsoid" size="{' '.join(map(str, axes))}"/>
      <body><freejoint/><geom name="c" type="capsule" size=".1 .2"/></body>
      <body><freejoint/><geom name="s" type="sphere" size="{radius}"/></body>
      <body><freejoint/><geom name="t" type="sphere" size=".1"/></body></worldbody>
      <contact><pair geom1="p" geom2="c"/><pair geom1="s" geom2="e" margin="{margin}"/>
      <pair geom1="t" geom2="e"/></contact></mujoco>''')
    model.geom_size[:] = model.geom_size.astype(dtype)
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    model.pair_margin[:] = model.pair_margin.astype(dtype)
    return model


def _check(dtype, offsets, hits, *, legacy=False, symmetric=False, margin=0, iterations=35):
    radius, axes = (.087, (.4, .23, .15)) if symmetric else (.1, (.5, .3, .2))
    mjm = _scene(dtype, legacy, radius, axes, margin, iterations)
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, [[0, 2], [3, 1], [4, 1]])
    assert layout.ncand == 4
    data = loader.make_data(model, len(offsets), dtype)
    data.geom_xmat[:] = np.eye(3)
    if not symmetric:
        data.geom_xmat[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data.geom_xpos[:, 2, 2] = 4
    data.geom_xpos[:, 1] = (.035, -.06, .025) if symmetric else (.125, -.25, .5)
    data.geom_xpos[:, 3] = data.geom_xpos[:, 1] + np.matvec(data.geom_xmat[:, 1], np.asarray(offsets, dtype))
    other_hits = np.arange(data.nenv) % 2 == 1
    data.geom_xpos[:, 4] = data.geom_xpos[:, 1]
    data.geom_xpos[:, 4, 2] += np.where(other_hits, axes[2] + .05, 2).astype(dtype)
    expected_hit = np.column_stack((hits, other_hits))
    data.pair_hit[:, 0] = ~other_hits
    data.pair_hit[:, 1:] = ~expected_hit
    for field in FIELDS:
        getattr(data, 'cand_' + field).fill(17)
    result = run_segment(model, data, SEGMENT, device='reference')
    np.testing.assert_array_equal(result.pair_hit[:, 1:], expected_hit)
    np.testing.assert_array_equal(result.pair_hit[:, 0], ~other_hits)
    np.testing.assert_array_equal(data.pair_hit[:, 1:], ~expected_hit)
    for field in FIELDS:
        values = getattr(result, 'cand_' + field)
        np.testing.assert_array_equal(getattr(data, 'cand_' + field), 17)
        np.testing.assert_array_equal(values[:, :2], 17)
        np.testing.assert_array_equal(values[:, 2:][~expected_hit], CONTACT_INACTIVE_DIST if field == 'dist' else 0)

    packed = compact(model.cast(dtype), result)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, mjd)
    depths = np.full(data.nenv, np.nan)
    for row in range(data.nenv):
        mjd.geom_xpos[:] = data.geom_xpos[row]
        mjd.geom_xmat[:] = data.geom_xmat[row].reshape(-1, 9)
        mujoco.mj_collision(mjm, mjd)
        assert packed.ncon[row] == mjd.ncon == expected_hit[row].sum()
        slots = np.flatnonzero(packed.contact_cand[row] >= 0)
        np.testing.assert_array_equal(packed.contact_cand[row, slots], np.flatnonzero(expected_hit[row]) + 2)
        for slot, contact in zip(slots, mjd.contact, strict=True):
            candidate = packed.contact_cand[row, slot]
            record = (contact.dist, contact.pos.copy(), contact.frame.reshape(3, 3).copy())
            if candidate == 2:
                depths[row] = contact.dist
            if symmetric and dtype == np.float32 and candidate == 2:
                if np.signbit(result.cand_frame[row, candidate, 0, 2]) != np.signbit(record[2][0, 2]):
                    record = _reflect_z(record, data.geom_xpos[row, 1].astype(float))
            want = dict(zip(('contact_' + field for field in FIELDS), record, strict=True))
            for source, prefix, index in ((result, 'cand_', candidate), (packed, 'contact_', slot)):
                got = {'contact_' + field: getattr(source, prefix + field)[row, index] for field in FIELDS}
                assert_fields(got, want, SEGMENT, dtype=dtype)
            np.testing.assert_array_equal(packed.contact_geom[row, slot], contact.geom)
    return depths


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reverse', [False, True])
def test_native_mixed(dtype, reverse):
    offsets = [(.43, .18, .05), (1, 0, 0), (.11, -.08, .06)]
    hits = [True, False, True]
    depths = _check(dtype, offsets[::-1] if reverse else offsets, hits)
    shallow, _, deep = depths[::-1] if reverse else depths
    assert deep < -dtype(.1) < shallow < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_native_symmetric(dtype):
    _check(dtype, [(.04, .01, 0)], [True], symmetric=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('legacy', [False, True])
def test_margin_and_separation(dtype, legacy):
    _check(dtype, [(.61, 0, 0), (.43, .18, .05), (.8, 0, 0)], [True, True, False], legacy=legacy, margin=.02)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_one_iteration(dtype):
    _check(dtype, [(0, 0, -.24), (.43, .18, .05)], [True, False], iterations=1)
