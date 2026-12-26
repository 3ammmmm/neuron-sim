"""Check static gathers against independently numbered MJCF trees."""

from dataclasses import astuple

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.core import sensor_frame_indices


def _tree(name):
    return f"""
    <body name="{name}">
      <joint name="{name}"/>
      <geom name="{name}" size=".1"/>
      <body name="{name}_tip" pos=".2 0 0">
        <geom name="{name}_tip" size=".05"/>
        <geom size=".02"/>
        <site name="{name}" pos="0 .1 0"/>
        <camera name="{name}" resolution="480 320"/>
      </body>
    </body>"""


def _compile(sensors, order="ab"):
    source = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        <geom name="fixed" size=".1"/>
        <site name="fixed"/>
        <camera name="fixed" resolution="480 320"/>
        {''.join(_tree(name) for name in order)}
      </worldbody>
      <sensor>{sensors}</sensor>
    </mujoco>""")
    return source, loader.put_model(source).cast(np.float32)


def _expected(first, second):
    obj = mujoco.mjtObj
    rows = {
        ("xbody", "world"): (obj.mjOBJ_XBODY, 0, "xpos", "xmat", None, 0, 0, False),
        ("site", "fixed"): (obj.mjOBJ_SITE, 0, "site_xpos", "site_xmat", "site_quat", 0, 0, False),
    }
    for name, root, tip, mount, geom in ((first, 1, 2, 1, 1), (second, 3, 4, 2, 4)):
        rows["body", name] = (obj.mjOBJ_BODY, root, "xipos", "ximat", "body_iquat", root, root, True)
        rows["xbody", name] = (obj.mjOBJ_XBODY, root, "xpos", "xmat", None, root, root, True)
        rows["geom", name] = (obj.mjOBJ_GEOM, geom, "geom_xpos", "geom_xmat", "geom_quat", root, root, True)
        rows["site", name] = (obj.mjOBJ_SITE, mount, "site_xpos", "site_xmat", "site_quat", tip, root, True)
        rows["camera", name] = (obj.mjOBJ_CAMERA, mount, "cam_xpos", "cam_xmat", "cam_quat", tip, root, True)
    return rows


@pytest.mark.parametrize("target", ["body", "xbody", "geom", "site", "camera"])
@pytest.mark.parametrize("reference", ["body", "xbody", "geom", "site", "camera"])
def test_moving_pair_and_reordering(target, reference):
    sensors = f"""
      <jointpos joint="a"/>
      <framepos objtype="{target}" objname="a" reftype="{reference}" refname="b"/>
      <jointvel joint="b"/>
      <framelinvel objtype="{reference}" objname="b" reftype="{target}" refname="a"/>
      <frameangvel objtype="{target}" objname="a" reftype="{reference}" refname="b"/>"""
    for order in ("ab", "ba"):
        source, model = _compile(sensors, order)
        expected = _expected(*order)
        rows = sensor_frame_indices.resolve(model)
        assert [row.sensor_id for row in rows] == [1, 3, 4]
        for row, left, right in zip(rows, [(target, "a"), (reference, "b"), (target, "a")],
                                    [(reference, "b"), (target, "a"), (reference, "b")], strict=True):
            assert row.sensor_type == source.sensor_type[row.sensor_id]
            assert astuple(row.obj) == expected[left]
            assert astuple(row.ref) == expected[right]
        assert rows[0].obj is rows[1].ref is rows[2].obj
        assert rows[0].ref is rows[1].obj is rows[2].ref
        assert sensor_frame_indices.resolve(model) is rows


def test_shared_reference_and_colliding_ids():
    sensors = "".join(f'<{kind} objtype="{target}" objname="a" reftype="site" refname="b"/>'
                      for kind, target in zip(("framequat", "framexaxis", "frameyaxis", "framezaxis", "framepos"),
                                              ("body", "xbody", "geom", "site", "camera"), strict=True))
    _, model = _compile(sensors)
    rows = sensor_frame_indices.resolve(model)
    expected = _expected("a", "b")
    for row, target in zip(rows, ("body", "xbody", "geom", "site", "camera"), strict=True):
        assert astuple(row.obj) == expected[target, "a"]
        assert astuple(row.ref) == expected["site", "b"]
        assert row.ref is rows[0].ref


@pytest.mark.parametrize("kind", ["framepos", "framequat", "framelinvel", "frameangvel"])
def test_implicit_world_explicit_world_and_fixed_site(kind):
    sensors = "".join(f'<{kind} objtype="site" objname="b" {ref}/>' for ref in (
        '', 'reftype="xbody" refname="world"', 'reftype="site" refname="fixed"'))
    _, model = _compile(sensors)
    implicit, world, fixed = sensor_frame_indices.resolve(model)
    expected = _expected("a", "b")
    assert implicit.ref is None
    assert astuple(world.ref) == expected["xbody", "world"]
    assert astuple(fixed.ref) == expected["site", "fixed"]
    assert implicit.obj is world.obj is fixed.obj
    assert astuple(implicit.obj) == expected["site", "b"]


@pytest.mark.parametrize("kind", ["magnetometer", "gyro", "velocimeter", "accelerometer", "force", "torque"])
def test_site_bindings(kind):
    _, model = _compile(f'<{kind} site="b"/>')
    row, = sensor_frame_indices.resolve(model)
    assert astuple(row.obj) == _expected("a", "b")["site", "b"]
    assert row.ref is None


def test_projection_and_acceleration():
    _, model = _compile('''<camprojection site="a" camera="b"/>
                           <framelinacc objtype="camera" objname="b"/>
                           <frameangacc objtype="site" objname="a"/>''')
    projection, linear, angular = sensor_frame_indices.resolve(model)
    expected = _expected("a", "b")
    assert astuple(projection.obj) == expected["site", "a"]
    assert astuple(projection.ref) == expected["camera", "b"]
    assert linear.obj is projection.ref
    assert angular.obj is projection.obj
    assert linear.ref is angular.ref is None


@pytest.mark.parametrize("sensors", ["", '<jointpos joint="a"/><subtreecom body="b"/><clock/>'])
def test_no_frame_declarations(sensors):
    _, model = _compile(sensors)
    assert sensor_frame_indices.resolve(model) == ()


@pytest.mark.parametrize("side", ["obj", "ref"])
@pytest.mark.parametrize("invalid", [-1, 3, "joint"])
def test_invalid_endpoint(side, invalid):
    source, _ = _compile('<framepos objtype="site" objname="a" reftype="site" refname="b"/>')
    if invalid == "joint":
        getattr(source, f"sensor_{side}type")[0] = mujoco.mjtObj.mjOBJ_JOINT
        error = NotImplementedError
    else:
        getattr(source, f"sensor_{side}id")[0] = invalid
        error = ValueError
    model = loader.put_model(source)
    with pytest.raises(error, match="frame object"):
        sensor_frame_indices.resolve(model)
