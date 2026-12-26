"""Exercise the launcher with two width-one pairs following a width-two family."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.fixtures import assert_fields
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _axial_candidates, _model, _reference, _rotation

SEGMENT = 'narrowphase_ellipsoid_ellipsoid'
FIELDS = ('dist', 'pos', 'frame')


def _scene(dtype, with_pairs=True):
    sizes = np.array([[.18, .09, .07], [.08, .14, .06], [.09, .045, .035], [.04, .07, .03]], dtype=dtype)
    bodies = ''.join(f'<body><freejoint/><geom name="e{idx}" type="ellipsoid" '
                     f'size="{" ".join(map(str, size.tolist()))}"/></body>' for idx, size in enumerate(sizes))
    pairs = '<pair geom1="e0" geom2="e1"/><pair geom1="e2" geom2="e3"/>' if with_pairs else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="p" type="plane" size="1 1 .01"/>
        <body><freejoint/><geom name="c" type="capsule" size=".1 .2"/></body>{bodies}</worldbody>
        <contact><pair geom1="p" geom2="c"/>{pairs}</contact></mujoco>''')
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    return loader.put_model(mjm), sizes


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('hits', [((True, False),), ((False, True), (True, False), (False, False), (True, True))],
                         ids=['single', 'mixed'])
def test_pair_slots(dtype, hits):
    model, sizes = _scene(dtype)
    data = loader.make_data(model, len(hits), dtype)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, [[0, 1], [2, 3], [4, 5]])
    assert layout.ncand == 4
    hits = np.asarray(hits)
    data.geom_xmat[:] = np.eye(3)
    data.geom_xpos[:, 3, 0] = np.where(hits[:, 0], .254, .33)
    data.geom_xmat[:, 4] = _rotation([1, 2, 3], .35, dtype)
    data.geom_xmat[:, 5] = _rotation([2, -1, 3], .58, dtype)
    data.geom_xpos[:, 5] = [.1065, .019, -.007]
    data.geom_xpos[~hits[:, 1], 5, 0] += .2
    data.pair_hit[:, 0] = np.arange(data.nenv) % 2 == 0
    data.pair_hit[:, 1:] = ~hits
    for field in FIELDS:
        getattr(data, 'cand_' + field).fill(17)
    before = {name: getattr(data, name).copy() for name in ('pair_hit', 'cand_dist', 'cand_pos', 'cand_frame')}

    result = run_segment(model, data, SEGMENT, device='reference')
    np.testing.assert_array_equal(result.pair_hit[:, 0], before['pair_hit'][:, 0])
    np.testing.assert_array_equal(result.pair_hit[:, 1:], hits)
    np.testing.assert_array_equal(result.cand_dist[:, 2:] < 0, hits)
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original)
    for field in FIELDS:
        values = getattr(result, 'cand_' + field)
        np.testing.assert_array_equal(values[:, :2], before['cand_' + field][:, :2])
        np.testing.assert_array_equal(values[:, 2:][~hits], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
    for name in vars(data):
        if name.startswith('contact_') or name in ('ncon', 'flags', 'overflow_count'):
            np.testing.assert_array_equal(getattr(result, name), getattr(data, name))

    for pair, first in enumerate((2, 4)):
        pair_sizes = sizes[2 * pair:2 * pair + 2]
        reference = _model(pair_sizes, model.opt)
        for env, hit in enumerate(hits[:, pair]):
            centers = data.geom_xpos[env, first:first + 2]
            rotations = data.geom_xmat[env, first:first + 2]
            want = _reference(reference, centers, rotations, int(hit))
            if not hit:
                continue
            got = {'contact_' + field: getattr(result, 'cand_' + field)[env, 2 + pair] for field in FIELDS}
            if pair == 0:
                if dtype == np.float32:
                    mirrors = _axial_candidates(pair_sizes, centers, rotations, model.opt, want)
                    want = mirrors[tuple(np.sign(got['contact_pos'][1:]))]
                np.testing.assert_array_equal(np.sign(got['contact_pos'][1:]), np.sign(want['contact_pos'][1:]))
                axes, components = [0, 0, 1, 1, 2], [1, 2, 0, 2, 0]
                np.testing.assert_array_equal(np.sign(got['contact_frame'][axes, components]),
                                              np.sign(want['contact_frame'][axes, components]))
            assert_fields(got, want, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_other_family_only(dtype):
    model, _ = _scene(dtype, with_pairs=False)
    data = loader.make_data(model, 3, dtype)
    assert run_segment(model, data, SEGMENT, device='reference') is data
