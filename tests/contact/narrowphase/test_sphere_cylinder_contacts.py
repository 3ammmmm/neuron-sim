"""Single sphere–cylinder contact: the kernel and the reference against MuJoCo C, then the reference alone.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.narrowphase.sphere_cylinder_contacts.reference import contacts
from tests.support import compiled

SEGMENT = 'narrowphase_sphere_cylinder'
SIZE = ((0.125, 0., 0.), (0.25, 0.5, 0.))
MARGIN, GAP = 1/64, 1/32
KERNEL_CASES = {
    'side': (.31, .08, -.1), 'top': (-.06, .02, .56), 'bottom': (0., -.1, -.54),
    'rim': (.27, -.05, -.55), 'separated': (.4, 0., .6), 'upper_rim': (.29, .04, .54),
    'deep_side': (.11, .05, .1), 'deep_cap': (.06, -.03, -.45),
    'gap_limit': (.421875, 0., 0.), 'past_gap': (np.nextafter(np.float32(.421875), np.float32(1)), 0., 0.),
    'cap_limit': (0., 0., -.671875), 'past_cap': (0., 0., np.nextafter(np.float32(.671875), np.float32(1))),
    'tie': (.125, 0., .375), 'exact_rim': (.25, 0., .5), 'axis': (0., 0., 0.),
}


def poses(names, dtype, rotate):
    positions = np.zeros((len(names), 2, 3), dtype)
    rotations = np.tile(np.eye(3, dtype=dtype), (len(names), 2, 1, 1))
    rotations[:, 0] = ((1, 0, 0), (0, 0, -1), (0, 1, 0))
    for env, name in enumerate(names):
        if name == 'exact_rim':
            rotations[env, 0] = ((0, 0, 1), (0, 1, 0), (-1, 0, 0))
        if rotate and name in ('side', 'top', 'bottom', 'rim', 'upper_rim', 'deep_side', 'deep_cap', 'separated'):
            angle = .31 * (env + 1)
            cosine, sine = np.cos(angle), np.sin(angle)
            rotations[env, 1] = ((cosine, 0, sine), (0, 1, 0), (-sine, 0, cosine))
            positions[env, 1] = (.19 * np.sin(env), -.07, .12)
        positions[env, 0] = positions[env, 1] + rotations[env, 1] @ np.asarray(KERNEL_CASES[name], dtype=dtype)
    return positions, rotations


def wrapper(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.narrowphase.sphere_cylinder_contacts.kernel import emit_contacts

    cx = _conv.Context(group)
    positions, rotations = cx.temp(2, 3), cx.temp(2, 9)
    outputs = tuple(tile.slot for tile in emit_contacts(cx, positions, rotations, SIZE, MARGIN, GAP))
    assert cx.live == group * 4 * (6 + 18 + 1 + 1 + 3 + 9)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(centers, matrices):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=centers)
        nisa.dma_copy(dst=slots[1], src=matrices)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            value = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[index])
            result.append(value)
        return tuple(result)

    cx.instructions['DMA'] += 2 + len(outputs)
    return kernel, cx


def pack(inputs, group):
    indices = np.arange(128 * group) % len(inputs[0])
    return tuple(array[indices].reshape(128, group, 2, -1) for array in inputs)


def unpack(outputs, count):
    return tuple(array.reshape((-1, *shape))[:count] for array, shape in
                 zip(outputs, ((), (), (3,), (3, 3)), strict=True))


def c_reference(inputs, size, margin, gap):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="c" type="cylinder" size="{float(size[1, 0])} {float(size[1, 1])}"/>
      <body><freejoint/><geom name="s" size="{float(size[0, 0])}"/></body></worldbody>
      <contact><pair geom1="s" geom2="c" margin="{float(margin)}" gap="{float(gap)}"/></contact></mujoco>''')
    data = mujoco.MjData(model)
    pair = [model.geom('s').id, model.geom('c').id]
    for centers, rotations in zip(*inputs, strict=True):
        data.qpos[:3] = centers[0]
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[pair] = centers.astype(np.float64)
        data.geom_xmat[pair] = rotations.reshape(2, 9).astype(np.float64)
        mujoco.mj_collision(model, data)
        assert data.ncon in (0, 1)
        if data.ncon:
            record = data.contact[0]
            np.testing.assert_array_equal(record.geom, pair)
            yield dict(contact_dist=record.dist, contact_pos=record.pos.copy(),
                       contact_frame=record.frame.reshape(3, 3).copy())
        else:
            yield None


def legal_record(name, center, actual, expected):
    """Only these axis-aligned fixtures have equal-distance feature candidates."""
    if name not in ('tie', 'exact_rim'):
        return expected
    candidates = [expected]
    for direction in ((-1., 0., 0.), (0., 0., -1.)):
        normal = np.asarray(direction)
        tangent = np.array([0., 1., 0.])
        candidates.append(dict(contact_dist=expected['contact_dist'],
                               contact_pos=center + normal * (SIZE[0][0] + .5 * expected['contact_dist']),
                               contact_frame=np.stack((normal, tangent, np.cross(normal, tangent)))))
    return min(candidates, key=lambda record: np.linalg.norm(actual['contact_frame'][0] - record['contact_frame'][0]))


def verify(names, inputs, outputs=None):
    from tests.support import kernel_contract_checks as _testing

    dtype = inputs[0].dtype.type
    size, margin, gap = np.asarray(SIZE, dtype=dtype), dtype(MARGIN), dtype(GAP)
    numpy_ref = contacts(*inputs, size, margin, gap)
    errors = np.zeros(3)
    for env, expected in enumerate(c_reference(inputs, size, margin, gap)):
        assert (expected is not None) == (names[env] not in ('separated', 'past_gap', 'past_cap'))
        reference = None
        for values in (numpy_ref,) if outputs is None else (numpy_ref, outputs):
            valid, dist, pos, frame = values
            assert valid[env] == int(expected is not None)
            if expected is None:
                continue
            actual = dict(contact_dist=dist[env], contact_pos=pos[env], contact_frame=frame[env])
            target = (legal_record(names[env], inputs[0][env, 0], actual, expected)
                      if dtype == np.float32 else expected)
            assert_fields(actual, target, SEGMENT, dtype=dtype)
            if reference is not None:
                want = target if names[env] in ('tie', 'exact_rim') else reference
                _testing.assert_kernel_fields(SEGMENT, '*', actual, {key: np.asarray(val, dtype=dtype)
                                                                     for key, val in want.items()})
                errors = np.maximum(errors, [np.max(abs(actual[key] - target[key])) for key in actual])
            reference = actual
    return errors


@pytest.mark.simulator
@pytest.mark.parametrize('name', KERNEL_CASES)
def test_pair(name):
    import nki

    from tests.support import kernel_contract_checks as _testing

    inputs = poses([name], np.float32, False)
    kernel, _ = wrapper(1)
    with _testing.simulator_only():
        outputs = nki.simulate(kernel)(*pack(inputs, 1))
    verify([name], inputs, unpack(outputs, 1))


@pytest.mark.simulator
@pytest.mark.parametrize('count', [7, 129])
def test_mixed(count):
    import nki

    from tests.support import kernel_contract_checks as _testing

    names = np.resize(list(KERNEL_CASES), count)
    group = (count + 127) // 128
    kernel, _ = wrapper(group)
    inputs = poses(names, np.float32, True)
    with _testing.simulator_only():
        outputs = nki.simulate(kernel)(*pack(inputs, group))
    verify(names, inputs, unpack(outputs, count))
    verify(names, poses(names, np.float64, True))


@pytest.mark.compiled
def test_compiled(tmp_path):
    compiler = compiled.fresh()
    names = np.resize(list(KERNEL_CASES), 129)
    inputs = poses(names, np.float32, True)
    kernel, cx = wrapper(2)
    neff, outputs = compiler.compile_trn2(kernel, *pack(inputs, 2), artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    verify(names, inputs, unpack(outputs, len(names)))


REFERENCE_CASES = [
    ('separated', (1.2, 0, 0), False),
    ('side', (0.31, 0.08, -0.1), True),
    ('top', (-0.06, 0.02, 0.56), True),
    ('bottom', (0, -0.1, -0.54), True),
    ('rim', (0.27, -0.05, -0.55), True),
    ('outside_rim', (0.4, 0, 0.6), False),
    ('inside_side', (0.125, 0, 0.125), True),
    ('inside_cap', (0, 0, -0.45), True),
    ('inside_tie', (0.125, 0, 0.375), True),
    ('coincident', (0, 0, 0), True),
    ('exact_rim', (0.25, 0, 0.5), True),
    ('gap_limit', (0.421875, 0, 0), True),
    ('beyond_gap', (0.422, 0, 0), False),
]


def _check(dtype, cases, rotate=False):
    size = np.array([[0.125, 0, 0], [0.25, 0.5, 0]], dtype=dtype)
    margin, gap = dtype(0.015625), dtype(0.03125)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="c" type="cylinder" size="{size[1, 0]} {size[1, 1]}"/>
      <body><freejoint/><geom name="s" size="{size[0, 0]}"/></body></worldbody>
      <contact><pair geom1="s" geom2="c" margin="{margin}" gap="{gap}"/></contact></mujoco>''')
    pair = [model.geom('s').id, model.geom('c').id]
    data = mujoco.MjData(model)
    mats = np.tile(np.eye(3, dtype=dtype), (len(cases), 2, 1, 1))
    mats[:, 0] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    positions = np.zeros((len(cases), 2, 3), dtype=dtype)
    for index, (_, local, _) in enumerate(cases):
        if rotate:
            angle = 0.37 * (index + 1)
            cosine, sine = np.cos(angle), np.sin(angle)
            mats[index, 1] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
            positions[index, 1] = (0.13 * index, -0.05, 0.21)
        positions[index, 0] = positions[index, 1] + mats[index, 1] @ np.asarray(local, dtype=dtype)

    valid, dist, pos, frame = contacts(positions, mats, size, margin, gap)
    assert valid.shape == (len(cases),) and valid.dtype == np.bool_
    for index, (name, _, expected_hit) in enumerate(cases):
        data.qpos[:3] = positions[index, 0]
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[pair] = positions[index]
        data.geom_xmat[pair] = mats[index].reshape(2, 9)
        mujoco.mj_collision(model, data)
        assert data.ncon == int(expected_hit), name
        assert int(valid[index]) == data.ncon, name
        for record in data.contact:
            np.testing.assert_array_equal(record.geom, pair)
            assert_fields(dict(contact_dist=dist[index], contact_pos=pos[index], contact_frame=frame[index]),
                          dict(contact_dist=record.dist, contact_pos=record.pos,
                               contact_frame=record.frame.reshape(3, 3)),
                          'narrowphase_sphere_cylinder', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', REFERENCE_CASES, ids=[case[0] for case in REFERENCE_CASES])
def test_single_pair(dtype, case):
    _check(dtype, [case])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotated_batch(dtype):
    _check(dtype, REFERENCE_CASES[:8], rotate=True)
