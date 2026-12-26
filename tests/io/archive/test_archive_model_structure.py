"""Saved structure descriptions: JSON round trips, and the same verdicts as a comparison of two models."""

import json
from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.io.archive.archive_model_compat import (
    STATE_AXES,
    check_model_compatibility,
    compare_structure,
    describe_structure,
)
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from tests.io.archive.test_archive_model_compat import _model, _xml

ORDERS = [(False, False, False), (True, True, True), (False, True, False), (False, False, True)]
REJECTED = [
    ('type="hinge"', 'type="slide"'),
    ('type="ball"', 'type="slide"'),
    ('type="hinge"', 'axis="1 0 0"'),
    ('type="hinge"', 'pos=".1 0 0"'),
    ('type="hinge"', 'ref="30"'),
    ('name="red"', 'name="green"'),
    ('name="red" mocap="true"', 'name="red"'),
    ('name="sarm"', 'name="tip"'),
    ('name="drive" joint="arm"', 'name="drive" joint="rail"'),
    ('joint="arm" dyntype', 'tendon="cord" dyntype'),
    ('dyntype="filter"', 'dyntype="integrator"'),
    ('joint1="arm"', 'joint1="rail"'),
    ('joint1="arm"', 'joint1="arm" joint2="rail"'),
    ('joint="arm" coef', 'joint="rail" coef'),
    ('name="read" joint="arm"', 'name="read" joint="rail"'),
    ('<jointpos', '<jointvel'),
    ('<body name="red" mocap="true"/>', ''),
]


def _plain(value):
    """A Difference value as plain JSON values, so model and description comparisons can be checked together."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _round_trip(description):
    return json.loads(json.dumps(description))


def _same_verdict(saved, target, reference):
    """compare_structure gives the status, indices and difference check_model_compatibility gives."""
    report = compare_structure(saved, target)
    assert report.status == reference.status
    assert report.indices == reference.indices
    if reference.difference is None:
        assert report.difference is None
    else:
        expected, actual = reference.difference, report.difference
        assert (actual.kind, actual.name, actual.field) == (expected.kind, expected.name, expected.field)
        assert (_plain(actual.source), _plain(actual.target)) == (_plain(expected.source), _plain(expected.target))
    return report


@pytest.mark.parametrize("order", ORDERS)
def test_description_is_json_ready(order):
    description = describe_structure(_model(_xml(*order)))
    assert set(description) == {"kinds", "axes"}
    assert _round_trip(description) == description
    assert set(description["axes"]) == {"qpos", "dof", "ctrl", "act", "mocap"}
    for entry in description["kinds"].values():
        assert len(entry["labels"]) == len(entry["properties"])


def test_description_lists_elements_in_model_order():
    description = describe_structure(_model(_xml(reverse=True)))
    bodies = description["kinds"]["body"]["labels"]
    assert bodies == ["world", "blue", "red", "base", "rail", "ball", "arm"]
    assert description["kinds"]["jnt"]["labels"] == ["base", "rail", "ball", "arm"]
    assert description["axes"]["mocap"] == ["blue", "red"]
    assert description["axes"]["qpos"][:7] == [["base", offset] for offset in range(7)]
    geoms = description["kinds"]["geom"]["labels"]
    assert all(isinstance(label, list) and len(label) == 2 and isinstance(label[0], str) for label in geoms)
    first = description["kinds"]["jnt"]["properties"][0]
    assert first["jnt_type"] == "FREE" and first["jnt_bodyid"] == "base"


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("trip", [False, True], ids=["live", "json"])
def test_permuted_models_match_the_model_comparison(order, trip):
    left, right = _model(_xml()), _model(_xml(*order))
    saved = describe_structure(left)
    if trip:
        saved = _round_trip(saved)
    report = _same_verdict(saved, right, check_model_compatibility(left, right))
    assert report.status == ("mapped" if any(order) else "direct")


@pytest.mark.parametrize("old,new", REJECTED)
def test_rejections_match_the_model_comparison(old, new):
    left, right = _model(_xml()), _model(_xml().replace(old, new))
    reference = check_model_compatibility(left, right)
    assert reference.status == "incompatible"
    report = _same_verdict(_round_trip(describe_structure(left)), right, reference)
    assert report.indices == {}


def test_physics_parameters_are_not_compared():
    left = _model(_xml())
    right = _model(_xml().replace("<mujoco>", '<mujoco><option timestep="0.02"/>')
                   .replace('<geom size=".1"/>', '<geom size=".1" mass="3"/>'))
    assert describe_structure(left) == describe_structure(right)
    report = compare_structure(describe_structure(left), right)
    assert report.status == "direct" and report.difference is None


def test_anonymous_elements_need_an_equal_description():
    def anonymous(reverse):
        return _model(_xml(reverse).replace('name="drive"', '').replace('name="other"', ''))

    saved = describe_structure(anonymous(False))
    labels = saved["kinds"]["actuator"]["labels"]
    assert {"index": 0} in labels and {"index": 2} in labels
    assert _round_trip(saved) == saved
    assert compare_structure(saved, anonymous(False)).status == "direct"
    report = compare_structure(_round_trip(saved), anonymous(True))
    assert report.status == "incompatible" and report.indices == {}
    assert (report.difference.kind, report.difference.field) == ("actuator", "ambiguous")
    assert check_model_compatibility(anonymous(False), anonymous(True)).difference.field == "ambiguous"


@pytest.mark.parametrize("field", ["jnt_qposadr", "jnt_dofadr", "actuator_actadr", "actuator_ctrladr"])
def test_invalid_layout_is_recorded_and_refused(field):
    model = _model(_xml())
    addresses = getattr(model, field).copy()
    addresses[-1] -= 1
    broken = replace(model, arrays={**model.arrays, field: addresses})
    description = describe_structure(broken)
    assert set(description) == {"invalid"}
    assert description["invalid"][2] == field
    assert _round_trip(description) == description

    report = compare_structure(description, model)
    assert report.status == "incompatible" and report.difference.field == field
    assert report.difference.source is not None and report.difference.target is None
    report = compare_structure(describe_structure(model), broken)
    assert report.status == "incompatible" and report.difference.field == field
    assert report.difference.source is None and report.difference.target is not None


@pytest.mark.parametrize("kind", ["body", "jnt", "actuator", "site", "eq"])
def test_duplicate_names_are_refused(kind):
    model = _model(_xml())
    field = f"name_{kind}adr"
    addresses = getattr(model, field).copy()
    addresses[-1] = addresses[-2]
    broken = replace(model, arrays={**model.arrays, field: addresses})
    report = compare_structure(describe_structure(broken), model)
    assert report.status == "incompatible"
    assert (report.difference.kind, report.difference.field) == (kind, "duplicate")


@pytest.mark.parametrize("saved", [
    None, [], {}, {"kinds": {}, "axes": {}}, {"kinds": {"body": {}}, "axes": {}, "extra": 1},
    {"invalid": "not a list"},
])
def test_malformed_descriptions_are_incompatible(saved):
    report = compare_structure(saved, _model(_xml()))
    assert report.status == "incompatible" and report.indices == {}
    assert (report.difference.kind, report.difference.field) == ("structure", "format")


def test_malformed_label_is_incompatible():
    saved = _round_trip(describe_structure(_model(_xml())))
    saved["kinds"]["jnt"]["labels"][0] = {"index": "zero"}
    report = compare_structure(saved, _model(_xml()))
    assert (report.difference.kind, report.difference.field) == ("structure", "format")


def test_empty_world():
    description = describe_structure(_model("<mujoco/>"))
    assert _round_trip(description) == description
    assert compare_structure(description, _model("<mujoco/>")).status == "direct"


def test_state_axes_cover_every_column_field():
    assert set(STATE_AXES) == set(STATE_FIELDS) - {"time"}
    assert set(STATE_AXES.values()) == {"qpos", "dof", "act", "ctrl", "eq", "body", "mocap"}
    with pytest.raises(TypeError):
        STATE_AXES["time"] = "qpos"
