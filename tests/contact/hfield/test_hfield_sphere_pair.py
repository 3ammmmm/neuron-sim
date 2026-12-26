"""One height field against one sphere: the NumPy records against MuJoCo, then the kernel in the NKI simulator and
as a trn2 compiled program against both.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.mesh import HField, make_convex
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from neuron_sim.runtime.loader import put_model
from tests.support import compiled
from tests.support import fixtures as testing

SEGMENT = 'narrowphase_hfield_sphere'
CASES = (((0, 0, 1), ()), ((-1.25, -.3, .16), (0,)), ((-.48, -.45, .22), (1, 2)),
         ((.5, 0, .35), (2, 3, 4, 9, 10, 11)), ((-1.56, -.4, .08), (0,)))
MIDPLANE = ((-1.25, -.3, -.125), (-1.15, -.3, -.125))
OFF_PLANE = ((-1.25, -.3, -.115), (-1.25, -.3, -.135))
TANGENT = (-1.25, -.3, .18 - 1e-10)


def scene(cases, dtype, flat=False, rotate=False, margin=0.):
    elevation = ' '.join(['0'] * 12 if flat else ['0', '1', '2', '3'] * 3)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><asset><hfield name="h" size="1.5 1 .4 .25"
        nrow="3" ncol="4" elevation="{elevation}"/></asset><worldbody>
        <body mocap="true"><geom type="hfield" hfield="h"/></body>
        <body><freejoint/><geom size=".18" margin="{margin}"/></body></worldbody></mujoco>''')
    for field in (model.hfield_size, model.geom_size, model.geom_rbound, model.geom_margin):
        field[:] = field.astype(dtype)
    field = HField(model.hfield_data.reshape(3, 4).astype(dtype), model.hfield_size[0].astype(dtype))
    origin, rotation, sphere, contacts = [], [], [], []
    state = mujoco.MjData(model)
    for env, (center, ids) in enumerate(cases):
        if rotate:
            quat = np.array([1., .08 * (1 + env % 4), -.16, .2])
            state.mocap_quat[0] = quat / np.linalg.norm(quat)
            state.mocap_pos[0] = [.4, -.3 * (env % 3), .7]
        mujoco.mj_kinematics(model, state)
        state.qpos[:3] = state.geom_xpos[0] + state.geom_xmat[0].reshape(3, 3) @ center
        mujoco.mj_kinematics(model, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        mujoco.mj_collision(model, state)
        assert state.ncon == len(ids)
        origin.append(state.geom_xpos[0].copy())
        rotation.append(state.geom_xmat[0].copy())
        sphere.append(state.geom_xpos[1].copy())
        contacts.append(dict(contact_dist=state.contact.dist.copy(), contact_pos=state.contact.pos.copy(),
                             contact_frame=state.contact.frame.reshape(-1, 3, 3).copy()))
    poses = tuple(np.array(value, dtype) for value in (origin, rotation, sphere))
    return field, poses, dtype(model.geom_size[1, 0]), contacts


def fields(records, env, mask):
    return dict(contact_dist=records.dist[env, mask], contact_pos=records.pos[env, mask],
                contact_frame=records.frame[env, mask].reshape(-1, 3, 3))


def same_side(reference, actual, tie):
    """Only for the exact flat midplane tie: reflect the entire reference record."""
    if not tie or np.sign(actual['contact_frame'][0, 0, 2]) == np.sign(reference['contact_frame'][0, 0, 2]):
        return reference
    frame, point = reference['contact_frame'].copy(), reference['contact_pos'].copy()
    frame[:, :, 2] *= -1
    frame[:, 2, :] *= -1
    point[:, 2] = -.25 - point[:, 2]
    return dict(contact_dist=reference['contact_dist'], contact_pos=point, contact_frame=frame)


@pytest.mark.parametrize('center', [*MIDPLANE, *OFF_PLANE, TANGENT],
                         ids=['tie', 'other_tie', 'above', 'below', 'tangent'])
def test_float64_reference(center):
    field, poses, radius, contacts = scene([(center, (0,))], np.float64, flat=True)
    records = hfield_sphere_pair(field, poses[0], poses[1].reshape(-1, 3, 3), poses[2], radius)
    slots = np.arange(2 * np.prod(np.array(field.hfield_data.shape) - 1))
    np.testing.assert_array_equal(records.prism_id, slots)
    np.testing.assert_array_equal(records.valid[0], slots == 0)
    np.testing.assert_array_equal(records.prism_id[records.valid[0]], [0])
    testing.assert_fields(fields(records, 0, records.valid[0]), contacts[0], SEGMENT, dtype=np.float64)


def check(cases, folder=None, *, group=1, flat=False, rotate=False, margin=0.):
    import nki

    from neuron_sim.contact.hfield.hfield_sphere_pair import kernel
    from tests.support import kernel_contract_checks as _testing

    field, poses, radius, contacts = scene(cases, np.float32, flat, rotate, margin)
    expected = hfield_sphere_pair(field, poses[0], poses[1].reshape(-1, 3, 3), poses[2], radius, margin)
    rows = np.arange(128 * group) % len(cases)

    def build_probe():
        probe = kernel.build(field, radius, margin, G=group)
        assert probe.sbuf_peak <= kernel._conv.CAPACITY
        return probe, [values[rows].reshape(shape) for values, shape in zip(poses, probe.shapes, strict=True)]

    if folder is None:
        with _testing.simulator_only():
            probe, args = build_probe()
            outputs = nki.simulate(probe.function)(*args)
    else:
        probe, args = build_probe()
        compile_trn2 = compiled.namespace()['compile_trn2']
        neff, outputs = compile_trn2(probe.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    nrow, ncol = field.hfield_data.shape
    count = 2 * (nrow - 1) * (ncol - 1)
    for value, width in zip(outputs, (1, 1, 1, 3, 9), strict=True):
        assert value.shape == (128, group, count, width)
    ids, valid, dist, pos, frame = (value.reshape(len(rows), count, -1) for value in outputs)
    records = kernel.PrismContacts(ids[..., 0], valid[..., 0], dist[..., 0], pos, frame)
    assert ids.dtype == valid.dtype == np.int32
    np.testing.assert_array_equal(expected.prism_id, np.arange(count))
    for env, (center, wanted_ids) in enumerate(cases):
        mask = records.valid[env].astype(bool)
        np.testing.assert_array_equal(records.valid[env], expected.valid[env])
        np.testing.assert_array_equal(records.prism_id[env], expected.prism_id)
        np.testing.assert_array_equal(records.prism_id[env, mask], wanted_ids)
        assert mask.sum() == len(contacts[env]['contact_dist'])
        actual = fields(records, env, mask)
        want = fields(expected, env, mask)
        tie = flat and not rotate and center in MIDPLANE
        _testing.assert_kernel_fields(SEGMENT, '*', actual, same_side(want, actual, tie))
        testing.assert_fields(actual, same_side(contacts[env], actual, tie), SEGMENT, dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('index', [0, 1, 2, 3], ids=['separated', 'single', 'cross_cell', 'six_at_vertex'])
def test_prisms(index):
    check([CASES[index]])


@pytest.mark.compiled
def test_compiled_prisms(tmp_path):
    check(CASES, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_kernel_mixed_poses(compiled, tmp_path):
    check([CASES[index % len(CASES)] for index in range(129)], tmp_path if compiled else None, group=2, rotate=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_kernel_margin(compiled, tmp_path):
    check([((-1.25, -.3, .23), (0,))] * 7, tmp_path if compiled else None, margin=.03)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_complete_tied_record(compiled, tmp_path):
    cases = [(center, (0,)) for center in (*MIDPLANE, *OFF_PLANE)]
    check([*cases, (TANGENT, ())], tmp_path if compiled else None, flat=True)


@pytest.mark.simulator
def test_rounded_tangency():
    check([(TANGENT, ())], flat=True)


def compare(centers, expected_ids, dtype, *, margin=0, rotated=False, elevation='0 1 2 3 0 1 2 3 0 1 2 3'):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <asset><hfield name="hill" size="1.5 1 .4 .3" nrow="3" ncol="4" elevation="{elevation}"/></asset>
      <worldbody><body mocap="true"><geom hfield="hill" type="hfield"/></body>
      <body><freejoint/><geom type="sphere" size=".18" margin="{margin}"/></body></worldbody></mujoco>''')
    for field in (mjm.hfield_size, mjm.geom_size, mjm.geom_rbound, mjm.geom_margin):
        field[:] = field.astype(dtype)
    model = put_model(mjm).cast(dtype)
    refs = testing.states(mjm, len(centers))
    for env, (ref, center) in enumerate(zip(refs, centers, strict=True)):
        if rotated:
            quat = np.array([1., .08 * (env + 1), -.16, .2])
            ref.mocap_quat[0] = quat / np.linalg.norm(quat)
            ref.mocap_pos[0] = [.4, -.3 * env, .7]
        mujoco.mj_kinematics(mjm, ref)
        ref.qpos[:3] = ref.geom_xpos[0] + ref.geom_xmat[0].reshape(3, 3) @ center
        mujoco.mj_kinematics(mjm, ref)
        ref.geom_xpos[:] = ref.geom_xpos.astype(dtype)
        ref.geom_xmat[:] = ref.geom_xmat.astype(dtype)
        mujoco.mj_collision(mjm, ref)
    xpos = np.array([ref.geom_xpos for ref in refs], dtype=dtype)
    xmat = np.array([ref.geom_xmat[0].reshape(3, 3) for ref in refs], dtype=dtype)
    field = make_convex(model).hfields[model.geom_dataid[0]]
    records = hfield_sphere_pair(field, xpos[:, 0], xmat, xpos[:, 1], model.geom_size[1, 0], margin)
    assert records.valid.shape == (len(refs), 12) and records.valid.dtype == bool
    for env, (ref, ids) in enumerate(zip(refs, expected_ids, strict=True)):
        mask = records.valid[env]
        assert ref.ncon == len(ids)
        assert mask.sum() == ref.ncon
        np.testing.assert_array_equal(records.prism_id[mask], ids)
        testing.assert_fields(dict(contact_dist=records.dist[env, mask], contact_pos=records.pos[env, mask],
                                   contact_frame=records.frame[env, mask]),
                              dict(contact_dist=ref.contact.dist, contact_pos=ref.contact.pos,
                                   contact_frame=ref.contact.frame.reshape(-1, 3, 3)),
                              'narrowphase_hfield_sphere', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('center,ids', [((0, 0, 1), []), ((-1.25, -.3, .16), [0]),
                                        ((-1.56, -.4, .08), [0]), ((-1.3, -.3, -.39), [0])],
                         ids=['separated', 'single', 'outer_edge', 'bottom'])
def test_features(center, ids, dtype):
    compare([center], [ids], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_adjacent_prisms(dtype):
    compare([(-1, -.48, .2), (-.48, -.45, .22), (.5, 0, .35)], [[0, 1], [1, 2], [2, 3, 4, 9, 10, 11]], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_mixed_poses(dtype):
    compare([(-1.25, -.3, .16), (2, 0, 0), (0, .5, .34)], [[0], [], [8, 9]], dtype, rotated=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_margin(dtype):
    compare([(-1.25, -.3, .23)], [[0]], dtype, margin=.03)


@pytest.mark.parametrize('dtype,ids', [(np.float32, []), (np.float64, [0])])
def test_rounding_at_flat_surface(dtype, ids):
    compare([(-1.25, -.3, .18 - 1e-10)], [ids], dtype, elevation=' '.join(['0'] * 12))


def test_twisted_cell():
    compare([(-1.2, -.3, .32)], [[0]], np.float64, elevation='0 3 0 1 2 1 2 3 0 1 2 0')
