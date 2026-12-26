import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.slots.capped_slot_source import capped_slot_source


def _check_table(result, env, slots, contact, table, horizontal):
    rows = np.flatnonzero(contact.dim == 1)
    ranked = rows[np.argsort(contact.dist[rows], kind='stable')]
    count = min(len(rows), len(slots))
    active = table[:count]
    assert table.shape == slots.shape and table.dtype.kind == 'i'
    np.testing.assert_array_equal(table[count:], -1)
    assert len(np.unique(active)) == count and np.all(np.isin(active, rows))
    if horizontal and result.dtype == np.float32:
        assert contact.dist[ranked[1]] == contact.dist[ranked[2]]
        assert active[0] == ranked[0] and active[1] in ranked[1:]
    else:
        np.testing.assert_array_equal(active, ranked[:count])
    got, want = {}, {}
    for field in ('geom', 'dist', 'pos', 'frame'):
        name = 'contact_' + field
        got[name] = getattr(result, name)[env, slots[:count]]
        want[name] = getattr(contact, field)[active].reshape(got[name].shape)
    testing.assert_fields(got, want, 'contact_assemble', dtype=result.dtype)


@pytest.fixture(params=[np.float32, np.float64])
def scene(request, monkeypatch):
    from tests.support.mujoco_reference import mjref

    dtype = request.param

    def run(poses, horizontal=False):
        ends = '-.125 0 0 .125 0 0' if horizontal else '-.125 0 .03125 .125 0 -.03125'
        mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default>
          <geom size=".125" contype="0" conaffinity="0"/><joint type="slide" axis="0 0 1"/>
          </default><custom><numeric name="max_contact_points" data="2"/></custom><worldbody>
          <geom name="floor" type="plane" size="4 4 .1"/>
          <body pos="-1 0 0"><joint/><geom name="other"/></body>
          <body><joint/><geom name="ball"/></body>
          <body pos="1 0 0"><joint/><geom name="rod" type="capsule" fromto="{ends}"/></body>
          </worldbody><contact><pair geom1="floor" geom2="other" condim="3"/>
          <pair geom1="floor" geom2="ball" condim="1"/><pair geom1="floor" geom2="rod" condim="1"/>
          </contact></mujoco>''')
        if dtype == np.float32:
            mjm = mjref.round_model_f32(mjm)
        model = loader.put_model(mjm)
        sources = []
        for ball, rod in poses:
            source = mujoco.MjData(mjm)
            source.qpos[:] = np.array([0, ball, rod], dtype=dtype)
            mujoco.mj_kinematics(mjm, source)
            source.geom_xpos[:] = source.geom_xpos.astype(dtype)
            source.geom_xmat[:] = source.geom_xmat.astype(dtype)
            mujoco.mj_collision(mjm, source)
            sources.append(source)
        data = loader.make_data(model, len(poses), dtype).replace(
            geom_xpos=np.array([source.geom_xpos for source in sources], dtype=dtype),
            geom_xmat=np.array([source.geom_xmat.reshape(-1, 3, 3) for source in sources], dtype=dtype))
        result = contact_assemble.run(model, data)
        slots = np.flatnonzero(make_contact_layout(model).contact_dim == 1)
        assert slots.size == 2
        tables = []
        for env, source in enumerate(sources):
            contact = source.contact
            table = capped_slot_source(result, env, slots, contact)
            _check_table(result, env, slots, contact, table, horizontal)
            tables.append(table)
        return np.stack(tables), sources

    return run


def test_same_pair(scene):
    tables, (source,) = scene([(.12, .05)])
    first, second = tables[0]
    assert first > second
    np.testing.assert_array_equal(source.contact.geom[first], source.contact.geom[second])
    assert not np.array_equal(source.contact.pos[first], source.contact.pos[second])


def test_over_capacity(scene):
    tables, (source,) = scene([(.01, .05)])
    assert np.count_nonzero(source.contact.dim == 1) == 3
    assert not np.array_equal(tables[0], [0, 1])


def test_spare_capacity(scene):
    tables, _ = scene([(.09, .5), (.5, .5)])
    np.testing.assert_array_equal(tables, [[1, -1], [-1, -1]])


def test_environment_swap(scene):
    poses = [(.12, .05), (.01, .05)]
    tables, _ = scene(poses)
    swapped, _ = scene(poses[::-1])
    assert set(tables[0]) != set(tables[1])
    np.testing.assert_array_equal(swapped, tables[::-1])


def test_cutoff_tie(scene):
    scene([(.01, .05)], horizontal=True)
