# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support_test.py, mjx/mujoco/mjx/_src/smooth_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, C references, batched boundary tests. C references, sidesite homotopy test model.
"""Single sphere/cylinder wraps, inside wraps and sidesite homotopy checks.
"""

import warnings

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import geom_indices
from neuron_sim.rigid.tendons.tendon_wrap import reference as _tendon_wrap
from tests.rigid.tendons.test_tendon import _check


def _model(kind, first, second, side=None, *, moving=False):
    sidesite = '' if side is None else 'sidesite="side"'
    side_site = '' if side is None else f'<site name="side" pos="{side}"/>'
    joint = '<freejoint/>' if moving else ''
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><option jacobian="sparse"/><worldbody>
      <body>{joint}<geom name="wrap" type="{kind}" size=".5 1"/>{side_site}</body>
      <body><joint type="slide" axis="1 2 3"/><geom size=".01"/>
        <site name="a" pos="{first}"/></body>
      <body><joint type="slide" axis="2 1 3"/><geom size=".01"/>
        <site name="b" pos="{second}"/></body>
    </worldbody><tendon><spatial><site site="a"/><geom geom="wrap" {sidesite}/>
      <site site="b"/></spatial></tendon></mujoco>
    """)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
@pytest.mark.parametrize("first,second,side", [
    ("-1 .5 0", "1 .5 0", None),
    (".5 0 0", "0 1 0", None),
    ("0 0 0", "1 0 0", None),
    ("1 0 0", "1 0 0", None),
    ("1 0 0", "-1 0 0", None),
    ("1 0 0", "0 1 0", "0 0 0"),
    ("1 0 0", "0 1 0", "-.1 0 0"),
    ("1 0 .3", "-1 0 -.2", "0 1 0"),
    ("1 0 .3", "-1 0 -.2", "0 -1 0"),
    ("-.5 1 0", ".5 1 0", "0 0 0"),
])
def test_boundary_states(dtype, kind, first, second, side):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _check(_model(kind, first, second, side), 7, dtype, resting=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
@pytest.mark.parametrize("side", ["0 1 0", "0 0 0"])
def test_moving_geometry(dtype, kind, nenv, side):
    mjm = _model(kind, "-1 .2 .3", "1 .3 -.2", side, moving=True)
    _check(mjm, nenv, dtype)
    model = loader.put_model(mjm).cast(dtype)
    tables = geom_indices(model)
    assert geom_indices(model) is tables
    assert all(not table.flags.writeable for table in tables)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("end,radius,status", [
    ([1, 0, 0, 0], 1, -1), ([0, 0, 1, 0], 1, -1),
    ([1, 0, 0, 1], 1e-16, -1), ([1e-16, 0, 0, 0], 1e-16, -1),
    ([0, 0, 1e-16, 0], 1e-16, -1), ([1, 0, 0, 1], .5, 0),
    ([1, 0, 0, .5], .5, -1), ([.75, 0, 0, .51], .5, -1),
    ([-.5, 1, .5, 1], .5, 0), ([1, 0, -1, 0], .5, -1),
    ([1, 0, 2, 0], .5, 0),
])
def test_wrap_inside(dtype, end, radius, status):
    endpoints = np.asarray(end, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual_status, points = _tendon_wrap.wrap_inside(endpoints, np.asarray(radius, dtype=dtype))
    np.testing.assert_array_equal(actual_status, status)
    if status < 0:
        np.testing.assert_array_equal(points, np.zeros(4, dtype=dtype))
    else:
        mjm = _model("cylinder", f'{end[0]} {end[1]} 0', f'{end[2]} {end[3]} 0', '0 0 0')
        mjm.geom_size[0, 0] = radius
        source = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, source)
        expected = source.wrap_xpos.reshape(-1, 3)[1:3, :2].reshape(4)
        testing.assert_fields({'ten_length': points}, {'ten_length': expected}, 'tendon', dtype=dtype)
    assert points.dtype == np.dtype(dtype)


def _sidesite_model(kind):
    positions, tendons = [], []
    quaternion = np.array([.8, .2, -.3, .4])
    quaternion /= np.linalg.norm(quaternion)
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    matrix = matrix.reshape(3, 3)
    position = np.array([.1, -.2, .3])
    cases = []
    for start in (.1, 1.3, 2.9, 4.4, 5.8):
        for sweep in (.4, 1.5, 2.8, 3.5, 4.5, 5.5):
            for direction in (1, -1):
                for len0, len1 in ((.1, .15), (.6, .8), (2, 1.7), (.6, 1.7)):
                    stop = start + direction * sweep
                    first = .5 * np.array([np.cos(start), np.sin(start)])
                    second = .5 * np.array([np.cos(stop), np.sin(stop)])
                    first += len0 * direction * np.array([np.sin(start), -np.cos(start)])
                    second -= len1 * direction * np.array([np.sin(stop), -np.cos(stop)])
                    delta = second - first
                    fraction = np.clip(-np.dot(delta, first) / np.dot(delta, delta), 0, 1)
                    if np.linalg.norm(first + fraction * delta) > .45:
                        continue
                    midpoint = start + direction * sweep / 2
                    cases.append(([*first, 0], [*second, 0], [np.cos(midpoint), np.sin(midpoint), 0],
                                  'rotated', ''))
    cases.extend([
        ([-4.17, -.44, 0], [-1.13, -1.53, 0], [-.79 * 1.5, .61 * 1.5, 0], 'r1', 'nowrap'),
        ([0, 2, 0], [0, -1, 0], [1.5, 0, 0], 'r05', ''),
        ([0, 2, 0], [0, -1, 0], [-1.5, 0, 0], 'r05', ''),
        ([1.001, -.01, 0], [1.001, .01, 0], [-2, 0, 0], 'r1', ''),
        ([1, -1e-7, 0], [1, 1e-7, 0], [-2, 0, 0], 'r1', 'fullwrap'),
    ])
    for index, (first, second, side, geom, name) in enumerate(cases):
        first, second, side = (np.array(point, dtype=float) for point in (first, second, side))
        if kind == 'cylinder':
            first[2], second[2] = .3, -.2
        if geom == 'rotated':
            first, second, side = (matrix @ point + position for point in (first, second, side))
        for label, point in (('a', first), ('b', second), ('side', side)):
            text = ' '.join(f'{value:.17g}' for value in point)
            positions.append(f'<site name="{label}{index}" pos="{text}"/>')
        for sidesite in ([f'sidesite="side{index}"'] + ([] if name == 'fullwrap' else [''])):
            tendon_name = f'name="{name}"' if name and sidesite else ''
            tendons.append(f'<spatial {tendon_name}><site site="a{index}"/>'
                           f'<geom geom="{geom}" {sidesite}/><site site="b{index}"/></spatial>')
    pos_text = ' '.join(map(str, position))
    quat_text = ' '.join(map(str, quaternion))
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <geom name="rotated" type="{kind}" size=".5 1" pos="{pos_text}" quat="{quat_text}"/>
      <geom name="r05" type="{kind}" size=".5 1"/>
      <geom name="r1" type="{kind}" size="1 1"/>{''.join(positions)}
      <body><joint type="slide"/><geom size=".1"/></body>
    </worldbody><tendon>{''.join(tendons)}</tendon></mujoco>
    """)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
def test_tendon_wrap_sidesite(dtype, kind):
    mjm = _sidesite_model(kind)
    output = _check(mjm, 1, dtype, resting=True)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert np.sum(source.ten_wrapnum == 4) > mjm.ntendon // 2
    assert source.ten_wrapnum[mjm.tendon('nowrap').id] == 2
    assert output.ten_length[0, mjm.tendon('fullwrap').id] > 2 * np.pi - 1e-3


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_dynamic_inside_selection(dtype):
    mjm = _model('cylinder', '-.5 1 0', '.5 1 0', '0 0 0')
    sources = [mujoco.MjData(mjm) for _ in range(7)]
    for index, source in enumerate(sources):
        mujoco.mj_forward(mjm, source)
        source.site_xpos[mjm.site('side').id] = [0, (0, .2, .49, .5, .8, -1, 2)[index], 0]
        mujoco.mj_tendon(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        output = launcher.run_segment(model, data, 'tendon', device='reference')
    want = np.asarray([source.ten_length for source in sources])
    testing.assert_fields({'ten_length': output.ten_length}, {'ten_length': want}, 'tendon', dtype=dtype)


def test_geometry_chain_supported():
    mjm = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><site name="a" pos="-2 0 0"/><site name="b" pos="2 0 0"/>
      <geom name="g0" type="cylinder" size=".1 1" pos="-.5 0 0"/>
      <geom name="g1" type="cylinder" size=".1 1" pos=".5 0 0"/>
      <site name="s0" pos="-.5 1 0"/><site name="s1" pos=".5 1 0"/>
    </worldbody><tendon><spatial><site site="a"/><geom geom="g0" sidesite="s0"/>
      <geom geom="g1" sidesite="s1"/><site site="b"/></spatial></tendon></mujoco>
    """)
    _check(mjm, 1, np.float64, resting=True)
