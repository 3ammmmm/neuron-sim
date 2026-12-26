import numpy as np
import pytest

from neuron_sim.solver.core.cone_shard_layout import plan_cone_shard_layout
from neuron_sim.solver.core.step_friction_cone import FrictionConeSim


def _sim(dims=(1, 3, 4, 6), cone='elliptic', nenv=2, dtype=np.float32):
    bodies = []
    for index, dim in enumerate(dims):
        fixed = 'range="-.2 .2" frictionloss=".1"' if index == 1 else ''
        bodies.append(f'''<body pos="{index} 0 .09">
          <joint type="slide" axis="0 0 1" {fixed}/>
          <geom size=".1" priority="1" condim="{dim}" contype="0"/>
        </body>''')
    xml = f'''<mujoco><option cone="{cone}"><flag island="disable"/></option>
      <worldbody><geom type="plane" size="0 0 .1" conaffinity="0"/>{''.join(bodies)}</worldbody></mujoco>'''
    return FrictionConeSim(xml, nenv, dtype=dtype)


def _plan(sim, mapping=((0, 0),), physical=1):
    return plan_cone_shard_layout(sim._model, sim._data, physical, mapping)


@pytest.mark.parametrize('cone,widths,kind', [('elliptic', (1, 3, 4, 6), 7), ('pyramidal', (1, 4, 6, 10), 6)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_group_permutation(cone, widths, kind, dtype):
    sim = _sim(cone=cone, dtype=dtype)
    sim.forward()
    data = sim._data
    assert data.qpos.dtype == dtype
    keys = [(1, 1), (3, 1), (3, 1)]
    blocks = []
    for slot, width in enumerate(widths):
        blocks.append(range(len(keys), len(keys) + width))
        keys.extend([(kind if slot else 5, slot)] * width)
    stride = len(keys)
    order = [2, 0, 3, 1]
    indices = [0, 1, 2] + [row for slot in order for row in blocks[slot]]
    for name in ('efc_type', 'efc_id', 'efc_active'):
        field = getattr(data, name)
        field[1] = field[1, indices]
    plan = _plan(sim, [(1, 0), (0, 2)], 4)
    assert plan.padding == (1, 3)
    assert list(zip(plan.efc_type, plan.efc_id, strict=True)) == keys
    for part, (source, target) in zip(plan.environments, [(1, 0), (0, 2)], strict=True):
        assert (part.global_env, part.local_env) == (source, target)
        assert part.fixed_source == range(source * stride, source * stride + 3)
        assert part.fixed_target == range(target * stride, target * stride + 3)
        for slot, (group, block) in enumerate(zip(part.groups, blocks, strict=True)):
            assert (group.efc_type, group.efc_id) == keys[block.start]
            assert group.active and group.contact_cand == slot
            assert list(group.target) == [target * stride + row for row in block]
            assert list(group.source) == [source * stride + indices.index(row) if source else row for row in block]


def test_partial_reset_and_first_frame():
    sim = _sim()
    sim.forward()
    sim.reset([1], qpos=np.array([[0, .3, 0, 0]], dtype=np.float32))
    before = _plan(sim, [(1, 0), (0, 1)], 2)
    reset, untouched = before.environments
    assert len(reset.groups) == 4 and all(not group.active and group.contact_cand == -1 for group in reset.groups)
    assert all(group.active for group in untouched.groups)
    sim.forward()
    after = _plan(sim, [(1, 0)])
    assert before.efc_id == after.efc_id and before.efc_type == after.efc_type
    assert sim._data.efc_active[1, 2]
    assert [group.active for group in after.environments[0].groups] == [True, False, True, True]
    assert [group.target.start for group in after.environments[0].groups] == [3, 4, 7, 11]
    assert reset.groups[0].contact_cand == -1


def test_candidate_order_is_not_row_ownership():
    sim = _sim((3, 3))
    sim.forward()
    data = sim._data
    data.contact_cand[0] = [1, 0]
    data.contact_geom[0] = data.contact_geom[0, ::-1, ::-1].copy()
    data.efc_active[0, 3:6] = False
    first, second = _plan(sim).environments[0].groups
    assert (first.efc_id, first.contact_cand, first.target, first.active) == (0, 1, range(3, 6), False)
    assert (second.efc_id, second.contact_cand, second.target, second.active) == (1, 0, range(6, 9), True)


def test_zeroed_fixed_prefix_after_reset():
    sim = _sim()
    sim.forward()
    sim.reset([0])
    sim._data.efc_type[0, :3] = 0
    sim._data.efc_id[0, :3] = 0
    with pytest.raises(ValueError, match='fixed'):
        _plan(sim)


def test_blank_contact_keys_read_as_the_layout_keys():
    """A reset row whose contact keys are all zero plans like one that holds the layout keys."""
    sim = _sim()
    sim.forward()
    sim.reset([0])
    expected = _plan(sim)
    fixed = len(expected.efc_type) - sum(len(group.target) for group in expected.environments[0].groups)
    sim._data.efc_type[0, fixed:] = 0
    sim._data.efc_id[0, fixed:] = 0
    assert _plan(sim) == expected


def test_tail():
    sim = _sim((6,), nenv=129)
    sim.forward()
    plan = _plan(sim, [(128, 0)], 128)
    assert plan.padding == tuple(range(1, 128))
    part, = plan.environments
    group, = part.groups
    assert not part.fixed_source and not part.fixed_target
    assert group.source == range(768, 774) and group.target == range(6)


def test_empty_shard():
    assert _plan(_sim(), [], 2).environments == ()


def test_no_contact_slots():
    sim = FrictionConeSim('''<mujoco><option><flag island="disable"/></option><worldbody>
        <body><joint frictionloss=".1"/><geom size=".1"/></body></worldbody></mujoco>''')
    plan = _plan(sim)
    assert plan.environments[0].groups == ()
    assert plan.efc_type == (1,) and plan.efc_id == (0,)


@pytest.mark.parametrize('field,index,value,reason', [
    ('efc_type', 1, 0, 'fixed'), ('efc_id', 0, 0, 'fixed'),
    ('efc_type', 6, 6, 'row identity'), ('efc_id', 5, 2, 'broken'),
    ('efc_id', 7, 1, 'repeated'), ('efc_id', 3, -1, 'invalid'),
    ('efc_active', 8, False, 'complete'), ('contact_dim', 2, 6, 'dimension'),
    ('contact_cand', 1, -1, 'complete'), ('contact_cand', 2, 0, 'duplicate'),
    ('contact_cand', 3, 4, 'invalid'), ('contact_geom', 1, [0, 3], 'identity'),
])
def test_invalid_identity(field, index, value, reason):
    sim = _sim()
    sim.forward()
    getattr(sim._data, field)[0, index] = value
    with pytest.raises(ValueError, match=reason):
        _plan(sim)


def test_split_inactive_group():
    sim = _sim()
    sim._data.efc_id[0, [5, 8]] = [2, 1]
    with pytest.raises(ValueError, match='broken'):
        _plan(sim)


@pytest.mark.parametrize('mapping', [[(0, 0), (1, 0)], [(1, 0), (1, 1)], [(2, 0)], [(0, 2)]])
def test_bad_mapping(mapping):
    with pytest.raises(ValueError, match='environment'):
        _plan(_sim(), mapping, 2)
