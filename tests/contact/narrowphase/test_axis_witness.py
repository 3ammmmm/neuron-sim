"""Principal-axis witnesses versus an independent native C collision: the reference, then the kernel simulated."""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.primitives.vector_math.reference import make_frame
from neuron_sim.contact.narrowphase.sphere_ellipsoid_axis_witness.reference import sphere_ellipsoid_axis_witness
from tests.contact.narrowphase.test_ellipsoid_ellipsoid_contacts import _rotation

SEGMENT = 'narrowphase_sphere_ellipsoid'


def _reference(radius, size, centers, origins, rotations):
    semiaxes = ' '.join(str(float(value)) for value in size)
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom name="ellipsoid" type="ellipsoid" size="{semiaxes}"/>
      <body><freejoint/><geom name="sphere" type="sphere" size="{float(radius)}"/></body>
      </worldbody><contact><pair geom1="sphere" geom2="ellipsoid"/></contact></mujoco>''')
    model.opt.ccd_tolerance = centers.dtype.type(model.opt.ccd_tolerance)
    data = mujoco.MjData(model)
    records = dict(contact_dist=[], contact_pos=[], contact_frame=[])
    for center, origin, rotation in zip(centers, origins, rotations, strict=True):
        data.qpos[:3] = center
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[0], data.geom_xmat[0] = origin, rotation.ravel()
        mujoco.mj_collision(model, data)
        assert data.ncon == 1
        contact = data.contact[0]
        np.testing.assert_array_equal(contact.geom, [1, 0])
        assert -radius < contact.dist < 0
        records['contact_dist'].append(contact.dist)
        records['contact_pos'].append(contact.pos.copy())
        records['contact_frame'].append(contact.frame.reshape(3, 3).copy())
    return records


def _case(rows, dtype):
    """Radius, semiaxes and one posed sphere center per row: rows 0-3 are long+, long-, short+, short-."""
    size = np.array([.31, .48, .19], dtype=dtype)
    radius = dtype(.09)
    axes = np.array([1, 1, 2, 2])[rows]
    signs = np.array([1, -1, 1, -1], dtype=dtype)[rows]
    rotations = np.stack([_rotation([2, -3, 1], .3 + row * .2, dtype) for row in rows])
    origins = np.asarray([[.13 + row * .07, -.24, .16] for row in rows], dtype=dtype)
    outward = rotations[np.arange(len(rows)), :, axes] * signs[:, None]
    centers = origins + outward * (size[axes] + radius * dtype(.92))[:, None]
    return radius, size, centers, origins, rotations


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rows', [[0], [1], [2], [3], [2, 0, 3, 1]],
                         ids=['long+', 'long-', 'short+', 'short-', 'mixed'])
def test_axis_witness(rows, dtype):
    radius, size, centers, origins, rotations = _case(rows, dtype)

    sphere, ellipsoid = sphere_ellipsoid_axis_witness(radius, size, centers, origins, rotations)
    assert sphere.dtype == ellipsoid.dtype == dtype
    assert sphere.shape == ellipsoid.shape == centers.shape
    sphere_length = np.linalg.norm(sphere - centers, axis=-1)
    ellipsoid_level = np.linalg.norm(np.vecmat(ellipsoid - origins, rotations) / size, axis=-1)
    for actual, expected in [(sphere_length, radius), (ellipsoid_level, 1.)]:
        assert_fields({'contact_dist': actual}, {'contact_dist': np.full(len(rows), expected)}, SEGMENT, dtype=dtype)

    delta = sphere - ellipsoid
    length = np.linalg.norm(delta, axis=-1)
    got = dict(contact_dist=-length, contact_pos=(sphere + ellipsoid) * .5,
               contact_frame=make_frame(delta / length[:, None]))
    assert_fields(got, _reference(radius, size, centers, origins, rotations), SEGMENT, dtype=dtype)


# Input tile widths in emit order: radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat (row-major).
WIDTHS = (1, 3, 3, 3, 9)


def _probe(group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.narrowphase.sphere_ellipsoid_axis_witness import kernel as axis_witness
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    inputs = [cx.temp(1, width) for width in WIDTHS]
    baseline = cx.live
    outputs = axis_witness.emit(cx, *inputs)
    assert [tile.shape for tile in outputs] == [(1, 3), (1, 3)]
    assert all(tile.ref()[1:] == (0, 1, 0, 3) for tile in outputs)
    assert all(tile.slot not in cx.free for tile in (*inputs, *outputs))
    assert len({tile.slot for tile in (*inputs, *outputs)}) == len(WIDTHS) + 2
    assert cx.live == baseline + 4 * group * 3 * len(outputs)
    assert cx.instructions['DMA'] == 0
    in_slots = tuple(tile.slot for tile in inputs)
    out_slots = tuple(tile.slot for tile in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat):
        slots = [nl.ndarray(shape, dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, dtypes, strict=True)]
        for slot, source in zip(in_slots, (radius, size, sphere_pos, ellipsoid_pos, ellipsoid_mat), strict=True):
            nisa.dma_copy(dst=slots[slot], src=source)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in out_slots:
            point = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=point, src=slots[slot])
            result.append(point)
        return tuple(result)

    return kernel


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_axis_witness_kernel(count):
    import nki

    from tests.support import kernel_contract_checks as _testing

    rows = np.arange(count) % 4
    radius, size, centers, origins, rotations = _case(rows, np.float32)
    group = (count + 127) // 128
    kernel = _probe(group)
    lanes = np.arange(128 * group) % count
    columns = (np.full((count, 1), radius, np.float32), np.tile(size, (count, 1)), centers, origins,
               rotations.reshape(count, 9))
    args = [np.ascontiguousarray(value[lanes].reshape(128, group, 1, width))
            for value, width in zip(columns, WIDTHS, strict=True)]
    with _testing.simulator_only():
        outputs = nki.simulate(kernel)(*args)
    assert len(outputs) == 2 and all(point.shape == (128, group, 1, 3) for point in outputs)
    sphere, ellipsoid = (np.asarray(point).reshape(128 * group, 3)[:count] for point in outputs)
    want_sphere, want_ellipsoid = sphere_ellipsoid_axis_witness(radius, size, centers, origins, rotations)
    for got, want in ((sphere, want_sphere), (ellipsoid, want_ellipsoid)):
        _testing.assert_kernel_fields(SEGMENT, '*', {'contact_pos': got}, {'contact_pos': want})
    delta = sphere - ellipsoid
    length = np.linalg.norm(delta, axis=-1)
    got = dict(contact_dist=-length, contact_pos=(sphere + ellipsoid) * .5,
               contact_frame=make_frame(delta / length[:, None]))
    assert_fields(got, _reference(radius, size, centers, origins, rotations), SEGMENT, dtype=np.float32)
