"""Local prism provenance uses MuJoCo's row/column/triangle traversal, not contact position.
"""

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield import hfield_convex_pair as _hfield_convex_pair
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.runtime import loader
from tests.contact.hfield import test_hfield_convex_pair as reference
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.cases.hfield_convex_c_cases import CASES
from tests.support.cases.hfield_convex_c_cases_2 import check_rebuild

SEGMENT = 'narrowphase_hfield_box'


@lru_cache
def _samples(case, dtype, rotated=False):
    check_rebuild(case)
    model = (reference._scene('box') if rotated else mujoco.MjModel.from_xml_string(case.xml))
    if rotated:
        model.geom_pos[0] = 0
        model.geom_quat[0] = (1, 0, 0, 0)
    model.geom_size[:] = model.geom_size.astype(dtype)
    model.hfield_size[:] = model.hfield_size.astype(dtype)
    state = mujoco.MjData(model)
    state.qpos[:] = case.qpos
    if rotated:
        state.qpos[:3] = (.125, -.0625, .22)
    mujoco.mj_kinematics(model, state)
    state.geom_xpos[:] = state.geom_xpos.astype(dtype)
    state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    mujoco.mj_collision(model, state)
    solid = reference._solid(model, state, 'box')
    converted = loader.put_model(model).cast(dtype)
    tables = make_convex(converted)
    xpos = state.geom_xpos.astype(dtype)
    xmat = state.geom_xmat.reshape(2, 3, 3).astype(dtype)
    valid, dist, pos, normal = _hfield_convex_pair.contacts(
        tables.hfields[converted.geom_dataid[0]], tables.hulls[tables.geom_convex[1]],
        xpos[:1], xmat[:1], xpos[1:], xmat[1:])
    samples = []
    contacts = iter(state.contact)
    count = 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1)
    assert count <= mujoco.mjMAXCONPAIR
    for slot in range(count):
        prism = reference._prism(model, state, slot)
        np.testing.assert_array_equal(prism.astype(dtype), prism)
        records = []
        hit = reference._overlap(prism, solid)
        assert valid[0, slot] == hit
        reference_record = None
        if hit:
            contact = next(contacts)
            assert tuple(contact.geom) == (0, 1)
            points = (reference._parallel_candidates(prism, solid, contact)
                      if dtype == np.float32 and not rotated else [contact.pos])
            records = [dict(cand_dist=np.asarray(contact.dist, dtype), cand_pos=np.asarray(point, dtype),
                            cand_frame=contact.frame.astype(dtype)) for point in points]
            basis = _math.make_frame(normal[0, slot])
            basis[0] = normal[0, slot]
            numpy_ref = dict(cand_dist=dist[0, slot], cand_pos=pos[0, slot], cand_frame=basis.reshape(9))
            _match(numpy_ref, records, lambda actual, want: testing.assert_fields(actual, want, SEGMENT, dtype=dtype))
            if len(records) == 1:
                reference_record = numpy_ref
        inputs = (prism.T, model.geom_size[1, :, None], state.geom_xpos[1, :, None], state.geom_xmat[1].reshape(3, 3))
        samples.append((tuple(field.astype(dtype) for field in inputs) + (np.array([[slot]], 'int32'),),
                        records, reference_record))
    assert next(contacts, None) is None
    return samples


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', CASES[:2], ids=lambda case: case.name)
def test_local_reference(case, dtype):
    samples = _samples(case, dtype)
    assert any(bool(records) for _, records, _ in samples) == bool(case.contacts)


def _match(actual, records, compare):
    errors = []
    for record in sorted(records, key=lambda item: np.linalg.norm(actual['cand_pos'] - item['cand_pos'])):
        try:
            compare(actual, record)
            return record
        except AssertionError as error:
            errors.append(error)
    raise errors[0]


def _assert_record(output, sample):
    from tests.support import kernel_contract_checks as _testing

    inputs, records, numpy_ref = sample
    valid, source, distance, position, frame = output
    np.testing.assert_array_equal(source, inputs[-1], strict=True)
    assert valid.item() == bool(records), 'valid'
    if records:
        actual = dict(cand_dist=distance.reshape(()), cand_pos=position.reshape(3), cand_frame=frame.reshape(9))
        compare = _testing.assert_kernel_fields
        record = _match(actual, records, lambda got, want: compare(SEGMENT, '*', got, want))
        if numpy_ref is not None:
            compare(SEGMENT, '*', actual, numpy_ref)
        return [np.max(np.abs(actual[key] - record[key])) for key in actual]
    return [0., 0., 0.]


def _run(count, folder=None, wrong=False):
    from neuron_sim.contact.hfield import hfield_box_prism as _hfield_box_prism
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    pool = [*_samples(CASES[0], np.float32), *_samples(CASES[1], np.float32), *_samples(CASES[0], np.float32, True)]
    order = np.random.default_rng(138).permutation(len(pool))
    order = [10, 9, *(index for index in order if index not in (9, 10))]
    samples = [pool[index] for index in np.resize(order, count)]
    group = (count + 127) // 128
    padded = [samples[index % count] for index in range(group * 128)]
    fields = zip(*(row[0] for row in padded), strict=True)
    arrays = [np.stack(field).reshape(128, group, *field[0].shape) for field in fields]
    if wrong:
        arrays[0][0, 0] = pool[9][0][0]
    kernel = _hfield_box_prism.build(G=group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if folder is None:
        with _testing.simulator_only():
            results = kernel.simulate_batch(*arrays)
    else:
        compiler = compiled.fresh()
        binary, results = compiler.compile_trn2(kernel.function, *arrays, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert Path(binary).stat().st_size
    flat = [field.reshape(-1, *field.shape[2:]) for field in results]
    for index, sample in enumerate(samples):
        _assert_record([field[index] for field in flat], sample)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_simulator(count):
    _run(count)


@pytest.mark.simulator
def test_neighbor_geometry():
    with pytest.raises(AssertionError, match='valid'):
        _run(1, wrong=True)


@pytest.mark.compiled
@pytest.mark.parametrize('count', [128, 129])
def test_compiled(tmp_path, count):
    _run(count, tmp_path)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_compiles('_hfield_box_prism', 'arm')


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.contact.hfield import hfield_box_prism as _hfield_box_prism
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 2):
        _testing.check_capacity('_hfield_box_prism', 'arm', group)
    with pytest.raises(_conv.CapacityError):
        _hfield_box_prism.build(G=128)
