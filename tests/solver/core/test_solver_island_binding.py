"""Independent fixed-slot and MuJoCo packed-index checks for solver islands."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.solver.core import solver_island_binding as binding
from neuron_sim.solver.sleep.newton_islands.reference import Islands, decompose


@pytest.fixture(scope='module')
def source():
    return mujoco.MjModel.from_xml_string('''
      <mujoco>
        <option solver="Newton" jacobian="dense"/>
        <default><joint type="slide"/><geom size=".1" contype="0" conaffinity="0"/></default>
        <worldbody>
          <body><joint name="a"/><joint name="b" axis="0 1 0"/><geom/></body>
          <body><joint/><geom/></body>
          <body><joint name="c"/><joint name="d" axis="1 0 0"/><geom/></body>
        </worldbody>
        <equality>
          <joint joint1="b" joint2="d"/>
          <joint joint1="c"/><joint joint1="a"/><joint joint1="d"/><joint joint1="b"/>
        </equality>
      </mujoco>''')


@pytest.fixture(scope='module')
def model(source):
    return loader.put_model(source)


@pytest.fixture(scope='module')
def spec(model):
    return binding.build(model)


def split():
    return Islands(np.array([2]), np.array([[0, -1, 1]]), np.array([[0, 0, -1, 1, 1]]),
                   np.array([[-1, 1, 0, 1, 0]]))


ACTIVE = np.array([[False, True, True, True, True]])


def test_static_destinations(spec, model):
    assert spec.efc_id == (0, 1, 2, 3, 4)
    assert spec.dof_treeid == (0, 0, 1, 2, 2)
    assert spec.rows.outputs == ('efc_force',)
    assert spec.dofs.outputs == ('qacc', 'qfrc_constraint')
    data = loader.make_data(model, 7, np.float32)
    for axis in (spec.rows, spec.dofs):
        for name in axis.outputs:
            field = getattr(data, name)
            assert field.shape == (7, axis.capacity)
            assert field.dtype == np.float32


def test_interleaved_slots(spec):
    frame = binding.describe(spec, split(), ACTIVE)
    binding.validate(frame, spec, split(), ACTIVE)
    np.testing.assert_array_equal(frame.rows.start, [[0, 2, -1]])
    np.testing.assert_array_equal(frame.rows.count, [[2, 2, 0]])
    np.testing.assert_array_equal(frame.rows.to_global, [[2, 4, 1, 3, -1]])
    np.testing.assert_array_equal(frame.rows.to_packed, [[-1, 2, 0, 3, 1]])
    np.testing.assert_array_equal(frame.rows.local, [[-1, 0, 0, 1, 1]])
    np.testing.assert_array_equal(frame.dofs.local, [[0, 1, -1, 0, 1]])
    np.testing.assert_array_equal(frame.dofs.to_global, [[0, 1, 3, 4, 2]])
    np.testing.assert_array_equal(frame.dofs.to_packed, [[0, 1, 4, 2, 3]])
    np.testing.assert_array_equal(frame.free_dof, [[False, False, True, False, False]])


def test_relabel_same_local_zero(spec):
    labels = Islands(np.array([2]), np.array([[1, -1, 0]]), np.array([[1, 1, -1, 0, 0]]),
                     np.array([[-1, 0, 1, 0, 1]]))
    frame = binding.describe(spec, labels, ACTIVE)
    for axis, expected in ((frame.rows, [1, 2]), (frame.dofs, [3, 0])):
        np.testing.assert_array_equal(axis.to_global[0, axis.start[0, :2]], expected)
        np.testing.assert_array_equal(axis.local[0, expected], [0, 0])
        np.testing.assert_array_equal(axis.owner[0, expected], [0, 1])
    with pytest.raises(ValueError, match='rows.owner'):
        binding.validate(frame, spec, split(), ACTIVE)


def test_join_then_split(spec):
    labels = split()
    before = binding.describe(spec, labels, ACTIVE)
    labels.nisland[:] = 1
    labels.tree_island[0, 2] = 0
    labels.dof_island[0, 3:] = 0
    labels.efc_island[:] = 0
    full = np.ones_like(ACTIVE)
    joined = binding.describe(spec, labels, full)
    after = binding.describe(spec, split(), ACTIVE)
    frames = (before, joined, after)
    assert [frame.dofs.local[0, 3] for frame in frames] == [0, 2, 0]
    assert [frame.rows.to_global[0, 0] for frame in frames] == [2, 0, 2]
    assert [frame.rows.count[0, 0] for frame in frames] == [2, 5, 2]
    with pytest.raises(ValueError, match='nisland'):
        binding.validate(before, spec, labels, full)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_formal_layout_and_padding(model, source, spec, nenv):
    states = []
    masks = ((0, 1, 1, 1, 1), (1, 1, 1, 1, 1), (0, 0, 0, 0, 0), (0, 1, 0, 0, 0))
    for env in range(nenv):
        state = mujoco.MjData(source)
        state.eq_active[:] = masks[env % len(masks)]
        mujoco.mj_forward(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    padded, valid = layout.pad(data, 1)
    labels = decompose(model, padded)
    frame = binding.describe(spec, labels, padded.efc_active, valid)
    binding.validate(frame, spec, labels, padded.efc_active, valid)
    np.testing.assert_array_equal(frame.valid, np.arange(padded.nenv) < nenv)
    for env, state in enumerate(states):
        assert frame.nisland[env] == state.nisland
        np.testing.assert_array_equal(frame.free_dof[env], state.dof_island == -1)
        for axis, indices in ((spec.rows, frame.rows), (spec.dofs, frame.dofs)):
            for field in ('start', 'count'):
                expected = getattr(state, getattr(axis, field))
                np.testing.assert_array_equal(getattr(indices, field)[env, :state.nisland], expected)
        slots = state.efc_id
        np.testing.assert_array_equal(frame.rows.to_global[env, :state.nefc], slots[state.map_iefc2efc])
        np.testing.assert_array_equal(frame.rows.to_packed[env, slots], state.map_efc2iefc)
        assert np.all(frame.rows.to_global[env, state.nefc:] == -1)
        if state.nisland:
            np.testing.assert_array_equal(frame.dofs.to_global[env], state.map_idof2dof)
            np.testing.assert_array_equal(frame.dofs.to_packed[env], state.map_dof2idof)
        else:
            np.testing.assert_array_equal(frame.dofs.to_global[env], np.arange(source.nv))
            np.testing.assert_array_equal(frame.dofs.to_packed[env], np.arange(source.nv))
    assert not frame.nisland[nenv:].any()
    assert not frame.free_dof[nenv:].any()
    for indices in (frame.rows, frame.dofs):
        for name, values in vars(indices).items():
            assert np.all(values[nenv:] == (0 if name == 'count' else -1))


def test_two_limit_sides_keep_distinct_slots():
    model = loader.put_model(mujoco.MjModel.from_xml_string('''
      <mujoco><worldbody><body><joint type="slide" range="-1 1"/><geom size=".1"/></body></worldbody></mujoco>'''))
    spec = binding.build(model)
    assert spec.efc_id == (0, 0)
    labels = Islands(np.ones(2, int), np.zeros((2, 1), int), np.zeros((2, 1), int), np.array([[0, -1], [-1, 0]]))
    frame = binding.describe(spec, labels, np.eye(2, dtype=bool))
    np.testing.assert_array_equal(frame.rows.to_global, [[0, -1], [1, -1]])


def test_zero_capacity():
    spec = binding.build(loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>')))
    empty = np.empty((1, 0), np.int32)
    labels = Islands(np.zeros(1, int), empty, empty, empty)
    frame = binding.describe(spec, labels, empty.astype(bool))
    assert frame.rows.to_global.shape == frame.dofs.to_global.shape == frame.free_dof.shape == (1, 0)


def test_unconstrained_model():
    model = loader.put_model(mujoco.MjModel.from_xml_string('''
      <mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'''))
    spec = binding.build(model)
    labels = Islands(np.array([0]), np.array([[-1]]), np.full((1, 6), -1), np.empty((1, 0), int))
    frame = binding.describe(spec, labels, np.empty((1, 0), bool))
    assert frame.rows.to_global.shape == (1, 0)
    assert frame.free_dof.all()
    np.testing.assert_array_equal(frame.dofs.to_global, [np.arange(6)])
    np.testing.assert_array_equal(frame.dofs.to_packed, [np.arange(6)])
    assert np.all(frame.dofs.local == -1)


def test_reject_consistent_but_wrong_row_pair(spec):
    labels = replace(split(), efc_island=np.array([[-1, 0, 1, 1, 0]]))
    wrong = binding.describe(spec, labels, ACTIVE)
    with pytest.raises(ValueError, match='rows.owner'):
        binding.validate(wrong, spec, split(), ACTIVE)


def test_reject_float_device_index(spec):
    frame = binding.describe(spec, split(), ACTIVE)
    rows = replace(frame.rows, to_packed=frame.rows.to_packed.astype(np.float32))
    with pytest.raises(ValueError, match='rows.to_packed'):
        binding.validate(replace(frame, rows=rows), spec, split(), ACTIVE)


@pytest.mark.parametrize('axis,field,slot,value', [
    ('rows', 'to_global', 0, 4), ('rows', 'to_global', 1, -1), ('rows', 'to_packed', 1, 0),
    ('rows', 'owner', 2, 1), ('rows', 'start', 1, 0), ('rows', 'count', 0, 1),
    ('dofs', 'to_global', 2, 0), ('dofs', 'to_packed', 2, -1), ('dofs', 'local', 4, 0),
])
def test_reject_broken_map(spec, axis, field, slot, value):
    frame = binding.describe(spec, split(), ACTIVE)
    getattr(getattr(frame, axis), field)[0, slot] = value
    with pytest.raises(ValueError, match=f'{axis}.{field}'):
        binding.validate(frame, spec, split(), ACTIVE)


@pytest.mark.parametrize('field,values,error', [
    ('efc_island', [[-1, -1, 0, 1, 0]], 'efc_active'),
    ('efc_island', [[0, 1, 0, 1, 0]], 'efc_active'),
    ('efc_island', [[-1, 0, 0, 0, 0]], 'without rows'),
    ('dof_island', [[1, 0, -1, 1, 1]], 'tree_island'),
    ('tree_island', [[0, -1, 2]], 'label'),
    ('nisland', [4], 'nisland'),
    ('nisland', [1.5], 'dtype'),
])
def test_reject_bad_partition(spec, field, values, error):
    labels = replace(split(), **{field: np.array(values)})
    with pytest.raises(ValueError, match=error):
        binding.describe(spec, labels, ACTIVE)
