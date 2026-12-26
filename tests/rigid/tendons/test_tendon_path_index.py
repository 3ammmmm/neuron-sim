from dataclasses import astuple

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons import tendon_path_index
from tests.rigid.tendons.test_tendon import _SLIDE
from tests.rigid.tendons.test_tendon import _SPOOL_XML

FIXED = '<fixed><joint joint="turn" coef="-1.3"/><joint joint="slide" coef=".25"/></fixed>'
LINE = '<spatial><site site="end"/><site site="top"/><site site="start"/></spatial>'
BALL = '<spatial><site site="start"/><geom geom="ball"/><site site="end"/></spatial>'
FORK = '''<spatial><site site="top"/><site site="start"/><pulley divisor="2.3"/>
          <site site="start"/><geom geom="ball" sidesite="side"/><site site="end"/>
          <pulley divisor=".75"/><site site="end"/><geom geom="post" sidesite="top"/>
          <site site="start"/><site site="top"/></spatial>'''
LEADING = '<spatial><pulley divisor="4"/><site site="top"/><site site="end"/></spatial>'


def _model(paths):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <site name="side" pos="0 -1 0"/><site name="start" pos="-1 0 0"/>
      <site name="top" pos=".4 1 0"/>
      <geom name="post" type="cylinder" size=".15 .4" pos=".4 .05 0"/>
      <geom name="ball" size=".2" pos="0 .05 0"/>
      <body pos="1 0 0"><joint name="slide" type="slide" axis="0 1 0"/>
        <joint name="turn"/><geom size=".05"/><site name="end"/></body>
      </worldbody><tendon>{paths}</tendon></mujoco>''')


def _check(source, dtype):
    model = loader.put_model(source).cast(dtype)
    index = tendon_path_index.build(model)
    assert tendon_path_index.build(model) is index
    assert len(index.paths) == source.ntendon
    assert len(index.items) == source.nwrap
    assert [slot for path in index.paths for slot in path.wraps] == list(range(source.nwrap))
    for tendon, path in enumerate(index.paths):
        start = int(source.tendon_adr[tendon])
        stop = start + int(source.tendon_num[tendon])
        assert path.tendon_type == source.tendon_type[tendon]
        assert path.wraps == range(start, stop)
        for slot in range(start, stop):
            item = index.items[slot]
            kind = source.wrap_type[slot]
            prm = float(dtype(source.wrap_prm[slot]))
            assert astuple(item) == (slot, kind, source.wrap_objid[slot], prm)
            geometry = kind in (int(mujoco.mjtWrap.mjWRAP_SPHERE), int(mujoco.mjtWrap.mjWRAP_CYLINDER))
            assert item.sidesite == (int(source.wrap_prm[slot]) if geometry else -1)
        if source.tendon_type[tendon] == int(mujoco.mjtTendon.mjTENDON_FIXED):
            assert not path.branches
            continue
        pulleys = np.flatnonzero(source.wrap_type[start:stop] == int(mujoco.mjtWrap.mjWRAP_PULLEY)) + start
        starts = [start] if start not in pulleys else []
        starts.extend(pulleys + 1)
        assert len(path.branches) == len(starts)
        for branch, first in zip(path.branches, starts, strict=True):
            last = next((slot for slot in pulleys if slot >= first), stop)
            assert branch.wraps == range(first, last)
            assert branch.pulley == (None if first == start else first - 1)
            if branch.pulley is not None:
                assert index.items[branch.pulley].wrap_prm == dtype(source.wrap_prm[first - 1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('paths', [
    '', FIXED, LINE, BALL, BALL.replace('ball', 'post'), FORK, LEADING,
    FIXED + FORK + LINE + FIXED + LEADING + BALL, FORK + FORK,
], ids=['empty', 'fixed', 'sites', 'sphere', 'cylinder', 'fork', 'leading', 'mixed', 'adjacent'])
def test_declarations(paths, dtype):
    _check(_model(paths), dtype)


@pytest.mark.parametrize('xml', [_SLIDE, _SPOOL_XML], ids=['chain', 'spool'])
def test_geometry_runs(xml):
    _check(mujoco.MjModel.from_xml_string(xml), np.float32)


@pytest.mark.parametrize('geom', ['ball', 'post'])
def test_dynamic_path_is_not_a_declaration(geom):
    source = _model(FIXED + BALL.replace('ball', geom) + LINE)
    model = loader.put_model(source).cast(np.float32)
    index = tendon_path_index.build(model)
    path = index.paths[1]
    assert astuple(path) == (mujoco.mjtTendon.mjTENDON_SPATIAL, range(2, 5), ((range(2, 5), None),))
    batch = loader.make_data(model, 129, np.float32)
    assert batch.wrap_obj.shape == (129, source.nwrap, 2)
    assert batch.wrap_xpos.shape == (129, source.nwrap, 6)
    lengths = []
    for slide, count in [(0., 4), (1., 2)]:
        data = mujoco.MjData(source)
        data.qpos[0] = slide
        mujoco.mj_forward(source, data)
        np.testing.assert_array_equal(data.ten_wrapnum, [0, count, 3])
        assert data.ten_wrapadr[2] == count
        assert data.ten_wrapadr[2] != index.paths[2].wraps.start
        lengths.append(data.ten_length[1])
    assert lengths[0] != lengths[1]
