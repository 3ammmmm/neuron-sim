import hashlib
import json
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.io.archive.archive_schema import compare_layouts, describe_layout, layout_fingerprint

XML = """<mujoco><worldbody>
<body name="left"><joint name="a"/><geom size=".1"/></body>
<body name="right"><joint name="b"/><geom size=".1"/></body>
<camera name="eye" resolution="5 3"/>
</worldbody>
<actuator><motor name="u" joint="a"/><motor name="v" joint="b"/></actuator>
<sensor><jointpos name="p" joint="a"/><jointpos name="q" joint="b"/></sensor></mujoco>"""


def compile_model(xml):
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


@pytest.fixture(scope="module")
def model():
    return compile_model(XML)


@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_host_storage(model, nenv, dtype):
    description = describe_layout(model, np.int64(nenv), dtype)
    assert description["environment"] == {"axis": 0, "nenv": nenv}
    fields = description["fields"]
    data = loader.make_data(model, nenv, dtype)
    assert set(fields) == vars(data).keys() - {"nenv", "dtype"}
    for name, field in fields.items():
        array = getattr(data, name)
        assert array.shape == (nenv, *field["shape"])
        assert array.dtype.name == field["dtype"]
    assert fields["time"] == dict(kind="real", dtype=dtype.__name__, stage="state", axes=[], shape=[], extension=False)
    assert fields["flags"]["dtype"] == "int32"
    assert fields["eq_active"]["dtype"] == "bool"
    assert fields["raster_rgb"]["shape"] == [1, 3, 5, 3]
    assert fields["raster_rgb"]["extension"] is True
    assert fields["M"]["shape"] == [2]
    assert fields["actuator_moment"]["axes"] == ["nout", "nv"]
    assert fields["actuator_moment"]["shape"] == [2, 2]


def test_canonical_order_and_json_roundtrip(model):
    table = layout.table(model)
    saved = describe_layout(model, 7, "f4", specs=dict(reversed(table.items())))
    target = describe_layout(compile_model(XML), 7, np.float32)
    assert saved == target == json.loads(json.dumps(saved))
    assert list(saved["fields"]) == sorted(table)
    target["topology"] = dict(reversed(target["topology"].items()))
    target["fields"]["ctrl"] = dict(reversed(target["fields"]["ctrl"].items()))
    assert compare_layouts(saved, target) == ()
    assert layout_fingerprint(saved) == layout_fingerprint(target)
    assert layout_fingerprint({"z": [2, 1], "a": 0}) == hashlib.sha256(b'{"a":0,"z":[2,1]}').hexdigest()


def test_parameters_are_not_topology(model):
    other = compile_model(XML.replace('size=".1"', 'size=".2"').replace("<mujoco>", '<mujoco model="long title">'))
    assert not np.array_equal(other.body_mass, model.body_mass)
    assert describe_layout(other, 1) == describe_layout(model, 1)


@pytest.mark.parametrize(("old", "new", "expected"), [
    ('body name="left"', 'body name="right"', ("body_names[1]", "left", "right")),
    ('motor name="u"', 'motor name="v"', ("actuator_names[0]", "u", "v")),
    ('jointpos name="p"', 'jointpos name="q"', ("sensor_names[0]", "p", "q")),
    ('joint="a"', 'joint="b"', ("actuator_trnid[0]", [0, -1], [1, -1])),
    ('name="p" joint="a"', 'name="p" joint="b"', ("sensor_objid[0]", 0, 1)),
    ('joint name="a"', 'joint type="slide" name="a"', ("jnt_type[0]", 3, 2)),
])
def test_same_width_topology(model, old, new, expected):
    xml = XML.replace(old, "SWAP", 1).replace(new, old, 1).replace("SWAP", new)
    saved = describe_layout(model, 1)
    target = describe_layout(compile_model(xml), 1)
    assert saved["fields"] == target["fields"]
    path, before, after = expected
    assert compare_layouts(saved, target) == (("topology", f"topology.{path}", before, after),)
    assert layout_fingerprint(saved) != layout_fingerprint(target)


def test_joint_reorder_updates_dependents(model):
    xml = XML.replace('joint name="a"', 'joint name="tmp"').replace('joint name="b"', 'joint name="a"')
    saved = describe_layout(model, 1)
    target = describe_layout(compile_model(xml.replace('joint name="tmp"', 'joint name="b"')), 1)
    assert saved["fields"] == target["fields"]
    assert compare_layouts(saved, target) == (
        ("topology", "topology.actuator_trnid[0]", [0, -1], [1, -1]),
        ("topology", "topology.jnt_names[0]", "a", "b"),
        ("topology", "topology.sensor_objid[0]", 0, 1),
    )


@pytest.mark.parametrize(("changes", "expected"), [
    ({"shape": ("nout",)}, [("axes", ["nu"], ["nout"])]),
    ({"shape": (2,)}, [("axes", ["nu"], [2])]),
    ({"shape": (1, 2)}, [("axes", ["nu"], [1, 2]), ("shape", [2], [1, 2])]),
    ({"stage": "vel"}, [("stage", "state", "vel")]),
    ({"kind": "int"}, [("dtype", "float64", "int32"), ("kind", "real", "int")]),
    ({"kind": "bool"}, [("dtype", "float64", "bool"), ("kind", "real", "bool")]),
])
def test_field_difference_table(model, changes, expected):
    spec = layout.FieldSpec("ctrl", ("nu",), "real", "state", "ctrl")
    saved = describe_layout(model, 7, specs={"ctrl": spec})
    target = describe_layout(model, 7, specs={"ctrl": replace(spec, **changes)})
    assert compare_layouts(saved, target) == tuple(
        (key, f"fields.ctrl.{key}", before, after) for key, before, after in expected
    )
    assert layout_fingerprint(saved) != layout_fingerprint(target)


@pytest.mark.parametrize(("name", "unknown", "missing"), [
    ("qpos", "unknown_field", "missing_field"),
    ("future_state", "unknown_extension", "missing_extension"),
    ("wrap_obj", "unknown_extension", "missing_extension"),
])
def test_directional_presence(model, name, unknown, missing):
    spec = layout.FieldSpec(name, ("nq",), "real", "state", name)
    full = describe_layout(model, 1, specs={name: spec})
    empty = describe_layout(model, 1, specs={})
    assert [diff[:2] for diff in compare_layouts(full, empty)] == [(unknown, f"fields.{name}")]
    assert [diff[:2] for diff in compare_layouts(empty, full)] == [(missing, f"fields.{name}")]
    assert layout_fingerprint(full) != layout_fingerprint(empty)


def test_all_differences_in_order(model):
    specs = layout.table(model)
    table = {name: specs[name] for name in ("time", "flags", "ctrl")}
    saved = describe_layout(model, 7, np.float32, specs=table)
    target = describe_layout(model, 129, np.float64, specs=table)
    saved["environment"]["axis"] = 1
    assert compare_layouts(saved, target) == (
        ("environment", "environment.axis", 1, 0),
        ("environment", "environment.nenv", 7, 129),
        ("dtype", "fields.ctrl.dtype", "float32", "float64"),
        ("dtype", "fields.time.dtype", "float32", "float64"),
    )


@pytest.mark.parametrize(("key", "before", "after"), [("axis", 0, 1), ("nenv", 7, 0)])
def test_environment_only(model, key, before, after):
    saved = describe_layout(model, 7)
    target = describe_layout(model, 7)
    target["environment"][key] = after
    assert compare_layouts(saved, target) == (("environment", f"environment.{key}", before, after),)
    assert layout_fingerprint(saved) != layout_fingerprint(target)


def test_counter_order_is_semantic(model):
    saved = describe_layout(model, 1)
    target = describe_layout(model, 1)
    columns = target["fields"]["overflow_count"]["columns"]
    columns["contact_overflow"], columns["raster_overflow"] = columns["raster_overflow"], columns["contact_overflow"]
    assert [diff[:2] for diff in compare_layouts(saved, target)] == [("columns", "fields.overflow_count.columns")]
    assert layout_fingerprint(saved) != layout_fingerprint(target)


def test_extension_resolved_size(model):
    target = compile_model(XML.replace('resolution="5 3"', 'resolution="3 5"'))
    specs = {"raster_depth": layout.table(model)["raster_depth"]}
    before = describe_layout(model, 1, specs=specs)
    after = describe_layout(target, 1, specs=specs)
    assert compare_layouts(before, after) == (
        ("shape", "fields.raster_depth.shape", [1, 3, 5], [1, 5, 3]),
        ("topology", "topology.cam_resolution[0]", [5, 3], [3, 5]),
    )


def test_empty_model_and_zero_batch():
    fields = describe_layout(compile_model("<mujoco/>"), 0)["fields"]
    assert fields["qpos"]["shape"] == [0]
    assert fields["time"]["shape"] == []
    assert fields["raster_depth"]["shape"] == [0, 0, 0]
    assert fields["raster_depth"]["axes"][1] != fields["raster_depth"]["axes"][2]
    assert fields["contact_pos"]["axes"][0] != fields["cand_pos"]["axes"][0]


def test_reject_alias(model):
    with pytest.raises(ValueError, match="ctrl.*qpos"):
        describe_layout(model, 1, specs={"ctrl": layout.table(model)["qpos"]})


@pytest.mark.parametrize(("nenv", "dtype", "error"), [
    (-1, np.float32, ValueError), (True, np.float32, TypeError), (1, np.int32, TypeError),
])
def test_invalid_header(model, nenv, dtype, error):
    with pytest.raises(error):
        describe_layout(model, nenv, dtype)
