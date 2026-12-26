"""Structural compatibility of an archived host Model and a target Model.

The archive must retain its source Model, or a description of its structure,
alongside the integration Data. A digest alone cannot describe a permutation.
Maps gather source indices in target order; they never permute environments or
vector components.

describe_structure writes the structure of a Model as plain JSON values, so a
state file can carry it; compare_structure matches such a description against
a live Model the way check_model_compatibility matches two Models.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data, EqType, JointType, Model, ObjType, TrnType, WrapType

OPERATOR = Operator(
    name="archive_model_compat",
    summary="Check structural compatibility of an archived model with a target model and remap saved state.",
    reference=(),
    kernel=(),
    static=(),
    host=("STATE_AXES", "Difference", "Compatibility", "check_model_compatibility", "describe_structure",
          "compare_structure", "restore_compatible_state"),
    device_entry=None,
    status="reference",
    internal=False,
)

_KINDS = ("body", "jnt", "geom", "site", "tendon", "actuator", "eq", "cam", "sensor")
_AXIS_KEYS = ("qpos", "dof", "ctrl", "act", "mocap")
_WIDTHS = {JointType.FREE: (7, 6), JointType.BALL: (4, 3), JointType.SLIDE: (1, 1), JointType.HINGE: (1, 1)}
_TRANSMISSION = {
    TrnType.JOINT: "jnt", TrnType.JOINTINPARENT: "jnt", TrnType.SLIDERCRANK: "site",
    TrnType.TENDON: "tendon", TrnType.SITE: "site", TrnType.BODY: "body",
}
_OBJECT = {
    ObjType.BODY: "body", ObjType.XBODY: "body", ObjType.JOINT: "jnt", ObjType.GEOM: "geom",
    ObjType.SITE: "site", ObjType.TENDON: "tendon", ObjType.ACTUATOR: "actuator",
    ObjType.CAMERA: "cam", ObjType.SENSOR: "sensor", ObjType.EQUALITY: "eq",
}

# The axis of every saved integration field whose columns follow model elements. Each value is a key of
# Compatibility.indices; axis 1 of the field is gathered in that index order. ``time`` has no such axis and is
# copied unchanged.
STATE_AXES = MappingProxyType({
    "qpos": "qpos", "qvel": "dof", "qacc_warmstart": "dof", "qfrc_applied": "dof",
    "act": "act", "ctrl": "ctrl", "eq_active": "eq", "xfrc_applied": "body",
    "mocap_pos": "mocap", "mocap_quat": "mocap",
})


@dataclass(frozen=True)
class Difference:
    kind: str
    name: str
    field: str
    source: object
    target: object


@dataclass(frozen=True)
class Compatibility:
    status: Literal["direct", "mapped", "incompatible"]
    indices: dict[str, tuple[int, ...]]
    difference: Difference | None = None


class _InvalidLayout(ValueError):
    pass


def _names(model, other, *, same=False):
    """Labels of every element, by kind; ``same`` says that ``other`` is ``model`` itself."""
    raw = bytes(model.names)
    tables = {}
    unchanged = None
    for kind in _KINDS:
        labels = []
        seen = {}
        addresses = getattr(model, f"name_{kind}adr")
        if len(addresses) != getattr(model, f"n{kind}"):
            raise _InvalidLayout(kind, "", "count", len(addresses))
        for index, address in enumerate(addresses):
            end = raw.find(b"\0", int(address))
            if address < 0 or end < 0 or (address and raw[address - 1]):
                raise _InvalidLayout(kind, index, "name_address", int(address))
            try:
                label = raw[address:end].decode()
            except UnicodeDecodeError as error:
                raise _InvalidLayout(kind, index, "name_encoding", int(address)) from error
            if label and label in seen:
                raise _InvalidLayout(kind, label, "duplicate", (seen[label], index))
            if not label and kind in ("geom", "site"):
                body = getattr(model, f"{kind}_bodyid")[index]
                if not 0 <= body < model.nbody:
                    raise _InvalidLayout(kind, index, f"{kind}_bodyid", int(body))
                owner = tables["body"][body]
                label = (owner, int(getattr(model, f"{kind}_type")[index]))
            if not label or label in seen:
                if unchanged is None:
                    unchanged = same or (
                        model.sizes == other.sizes and model.arrays.keys() == other.arrays.keys() and all(
                            np.array_equal(array, other.arrays[key]) for key, array in model.arrays.items()
                        )
                    )
                if not unchanged:
                    raise _InvalidLayout(kind, index, "ambiguous", label)
                label = (index,)
            seen[label] = index
            labels.append(label)
        tables[kind] = labels
    return tables


def _properties(model, names, kind, index):
    def ref(table, slot):
        if slot == -1:
            return None
        if table not in names or not 0 <= slot < len(names[table]):
            raise ValueError(f"invalid reference: {table}[{slot}]")
        return names[table][slot]

    if kind == "body":
        yield "body_parentid", ref("body", model.body_parentid[index])
        yield "mocap", bool(model.body_mocapid[index] >= 0)
    elif kind == "jnt":
        joint = JointType(model.jnt_type[index])
        yield "jnt_type", joint.name
        yield "jnt_bodyid", ref("body", model.jnt_bodyid[index])
        yield "jnt_axis", tuple(model.jnt_axis[index])
        yield "jnt_pos", tuple(model.jnt_pos[index])
        if joint in (JointType.HINGE, JointType.SLIDE):
            yield "qpos0", float(model.qpos0[model.jnt_qposadr[index]])
        start = model.jnt_dofadr[index]
        width = _WIDTHS[joint][1]
        yield "dof_parentid", tuple(ref("dof", slot) for slot in model.dof_parentid[start:start + width])
    elif kind in ("geom", "site", "cam"):
        yield f"{kind}_bodyid", ref("body", getattr(model, f"{kind}_bodyid")[index])
        if kind == "cam":
            yield "cam_targetbodyid", ref("body", model.cam_targetbodyid[index])
        else:
            yield f"{kind}_type", int(getattr(model, f"{kind}_type")[index])
    elif kind == "tendon":
        start = model.tendon_adr[index]
        path = []
        for slot in range(start, start + model.tendon_num[index]):
            wrap = WrapType(model.wrap_type[slot])
            table = {WrapType.JOINT: "jnt", WrapType.SITE: "site"}.get(wrap, "geom")
            obj = None if wrap == WrapType.PULLEY else ref(table, model.wrap_objid[slot])
            param = model.wrap_prm[slot]
            if wrap in (WrapType.SPHERE, WrapType.CYLINDER):
                param = ref("site", int(param))
            path.append((wrap.name, obj, param))
        yield "wrap", tuple(path)
    elif kind == "actuator":
        trn = TrnType(model.actuator_trntype[index])
        yield "actuator_trntype", trn.name
        yield "actuator_trnid", tuple(ref(_TRANSMISSION[trn], slot) for slot in model.actuator_trnid[index])
        for field in ("actuator_dyntype", "actuator_actnum", "actuator_ctrlnum", "actuator_outnum"):
            yield field, int(getattr(model, field)[index])
    elif kind == "eq":
        eq = EqType(model.eq_type[index])
        yield "eq_type", eq.name
        yield "eq_objtype", int(model.eq_objtype[index])
        table = {EqType.JOINT: "jnt", EqType.TENDON: "tendon"}.get(eq, _OBJECT.get(model.eq_objtype[index]))
        yield "eq_obj1id", ref(table, model.eq_obj1id[index])
        yield "eq_obj2id", ref(table, model.eq_obj2id[index])
    elif kind == "sensor":
        yield "sensor_type", int(model.sensor_type[index])
        yield "sensor_dim", int(model.sensor_dim[index])
        for prefix in ("sensor_obj", "sensor_ref"):
            objtype = int(getattr(model, prefix + "type")[index])
            yield prefix + "type", objtype
            yield prefix + "id", ref(_OBJECT.get(objtype), getattr(model, prefix + "id")[index])


def _axes(model, names):
    axes = {key: [] for key in ("qpos", "dof", "ctrl", "act", "mocap")}
    for index, name in enumerate(names["jnt"]):
        widths = _WIDTHS.get(model.jnt_type[index])
        if widths is None:
            raise _InvalidLayout("jnt", name, "jnt_type", int(model.jnt_type[index]))
        for key, width in zip(("qpos", "dof"), widths, strict=True):
            start = getattr(model, f"jnt_{key}adr")[index]
            if start != len(axes[key]):
                raise _InvalidLayout("jnt", name, f"jnt_{key}adr", int(start))
            axes[key].extend((name, offset) for offset in range(width))
        dof_start = model.jnt_dofadr[index]
        for slot in range(dof_start, dof_start + widths[1]):
            if slot >= model.nv or model.dof_jntid[slot] != index:
                raise _InvalidLayout("jnt", name, "dof_jntid", slot)
            if model.dof_bodyid[slot] != model.jnt_bodyid[index]:
                raise _InvalidLayout("jnt", name, "dof_bodyid", slot)
    for index, name in enumerate(names["actuator"]):
        for key in ("ctrl", "act"):
            width = int(getattr(model, f"actuator_{key}num")[index])
            start = getattr(model, f"actuator_{key}adr")[index]
            if width < 0 or (width and start != len(axes[key])):
                raise _InvalidLayout("actuator", name, f"actuator_{key}adr", (int(start), width))
            axes[key].extend((name, offset) for offset in range(width))
    for index, name in enumerate(names["body"]):
        slot = model.body_mocapid[index]
        if slot >= 0:
            if slot != len(axes["mocap"]):
                raise _InvalidLayout("body", name, "body_mocapid", int(slot))
            axes["mocap"].append(name)
    for key, size in zip(axes, (model.nq, model.nv, model.nu, model.na, model.nmocap), strict=True):
        if len(axes[key]) != size:
            raise _InvalidLayout(key, "", "width", (len(axes[key]), size))
    return axes


def _fail(kind, name, field, before, after):
    return Compatibility("incompatible", {}, Difference(kind, str(name), field, before, after))


def _match(left, right, left_properties, right_properties):
    """Match the labels of two tables, then compare matched properties.

    ``left`` and ``right`` map every kind and axis key to its labels.
    ``*_properties(kind, index)`` yield ``(field, value)`` pairs in a fixed
    order; they may raise ValueError for a broken reference.
    """
    indices = {}
    for kind in _KINDS:
        lookup = {name: index for index, name in enumerate(left[kind])}
        for name in right[kind]:
            if name not in lookup:
                return _fail(kind, name, "identity", None, name)
        if len(lookup) != len(right[kind]):
            missing = next(name for name in lookup if name not in right[kind])
            return _fail(kind, missing, "identity", missing, None)
        indices[kind] = tuple(lookup[name] for name in right[kind])

        for dst, src in enumerate(indices[kind]):
            name = right[kind][dst]
            try:
                before = left_properties(kind, src)
                after = right_properties(kind, dst)
                for (field, old), (_, new) in zip(before, after, strict=True):
                    if old != new:
                        return _fail(kind, name, field, old, new)
            except ValueError as error:
                return _fail(kind, name, "reference", str(error), None)
    for key in _AXIS_KEYS:
        lookup = {label: index for index, label in enumerate(left[key])}
        indices[key] = tuple(lookup[label] for label in right[key])
    mapped = any(order != tuple(range(len(order))) for order in indices.values())
    return Compatibility("mapped" if mapped else "direct", indices)


def check_model_compatibility(source: Model, target: Model) -> Compatibility:
    """Compare loader snapshots, not physics parameters or derived buffers.

    Unnamed state objects only permit an unchanged snapshot. Anonymous geoms
    and sites can also be identified by a unique owner and type.
    """
    tables = []
    for model, other in ((source, target), (target, source)):
        try:
            names = _names(model, other)
            names.update(_axes(model, names))
        except _InvalidLayout as error:
            kind, name, field, detail = error.args
            before, after = (None, detail) if tables else (detail, None)
            return _fail(kind, name, field, before, after)
        tables.append(names)
    left, right = tables
    return _match(left, right,
                  lambda kind, index: _properties(source, left, kind, index),
                  lambda kind, index: _properties(target, right, kind, index))


def _json(value):
    """``value`` as plain JSON values; a label given only by its index, ``(index,)``, becomes {"index": index}."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (tuple, list, np.ndarray)):
        items = list(value)
        if len(items) == 1 and type(items[0]) is int:
            return {"index": items[0]}
        return [_json(item) for item in items]
    raise TypeError(f"no JSON form for {type(value).__name__}")


def _label(value):
    """The hashable label a JSON value stands for: the inverse of _json on labels."""
    if isinstance(value, dict):
        if value.keys() != {"index"} or type(value["index"]) is not int:
            raise ValueError("invalid label")
        return (value["index"],)
    if isinstance(value, list):
        return tuple(_label(item) for item in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError("invalid label")


def _by_index(value):
    """True when a JSON label holds a label given only by its index."""
    if isinstance(value, dict):
        return True
    return isinstance(value, list) and any(_by_index(item) for item in value)


def describe_structure(model: Model) -> dict:
    """A JSON-ready description of the state layout of ``model``.

    The result holds, per kind (body, jnt, geom, site, tendon, actuator, eq,
    cam, sensor), the labels of the elements in model order and the properties
    check_model_compatibility compares, plus the qpos, dof, ctrl, act and mocap
    axes. It has two keys, "kinds" and "axes". Tuples become lists and NumPy
    scalars become Python numbers, so ``json.loads(json.dumps(d)) == d``.

    An element is labelled by its name; an anonymous geom or site by its body
    and type. An element that only its index can label is written as
    {"index": i}; compare_structure accepts such labels only when the two
    descriptions are equal. A model whose layout cannot be described gives
    {"invalid": [kind, name, field, detail]}.

    Physics parameters (masses, gains, timestep) are not part of the
    description; only the layout is.
    """
    try:
        names = _names(model, model, same=True)
        names.update(_axes(model, names))
        kinds = {}
        for kind in _KINDS:
            properties = []
            for index, label in enumerate(names[kind]):
                try:
                    pairs = _properties(model, names, kind, index)
                    properties.append({field: _json(value) for field, value in pairs})
                except _InvalidLayout:
                    raise
                except ValueError as error:
                    return {"invalid": [kind, _json(label), "reference", str(error)]}
            kinds[kind] = {"labels": [_json(label) for label in names[kind]], "properties": properties}
    except _InvalidLayout as error:
        return {"invalid": [_json(part) for part in error.args]}
    return {"kinds": kinds, "axes": {key: [_json(label) for label in names[key]] for key in _AXIS_KEYS}}


def _tables(description):
    """Labels per kind and axis key, and properties per kind, of a description; ValueError if malformed."""
    if not isinstance(description, dict) or set(description) != {"kinds", "axes"}:
        raise ValueError("not a structure description")
    kinds, axes = description["kinds"], description["axes"]
    if not isinstance(kinds, dict) or set(kinds) != set(_KINDS):
        raise ValueError("invalid kinds")
    if not isinstance(axes, dict) or set(axes) != set(_AXIS_KEYS):
        raise ValueError("invalid axes")
    names, properties = {}, {}
    for kind in _KINDS:
        entry = kinds[kind]
        if not isinstance(entry, dict) or set(entry) != {"labels", "properties"}:
            raise ValueError(f"invalid {kind} entry")
        labels, values = entry["labels"], entry["properties"]
        if (not isinstance(labels, list) or not isinstance(values, list) or len(labels) != len(values)
                or not all(isinstance(value, dict) for value in values)):
            raise ValueError(f"invalid {kind} entry")
        names[kind] = [_label(label) for label in labels]
        properties[kind] = values
    for key in _AXIS_KEYS:
        if not isinstance(axes[key], list):
            raise ValueError(f"invalid {key} axis")
        names[key] = [_label(label) for label in axes[key]]
    return names, properties


def compare_structure(saved: dict, target: Model) -> Compatibility:
    """check_model_compatibility between a saved description and a model.

    ``saved`` is a describe_structure result, possibly after a JSON round
    trip. The result has the same meaning as for check_model_compatibility:
    "direct" when every element sits at the same index, "mapped" with the
    gather indices when elements were re-ordered, "incompatible" with the
    first Difference otherwise. Differences hold JSON values. A label given
    only by its index is refused as "ambiguous" unless the two descriptions
    are equal. A malformed description is "incompatible" with the kind
    "structure" and the field "format".
    """
    current = describe_structure(target)
    for side, description in enumerate((saved, current)):
        invalid = description.get("invalid") if isinstance(description, dict) else None
        if invalid is None:
            continue
        if not isinstance(invalid, list) or len(invalid) != 4:
            return _fail("structure", "", "format", "invalid entry is malformed", None)
        kind, name, field, detail = invalid
        before, after = (detail, None) if side == 0 else (None, detail)
        return _fail(kind, name, field, before, after)
    try:
        left, left_values = _tables(saved)
    except (TypeError, ValueError) as error:
        return _fail("structure", "", "format", str(error), None)
    right, right_values = _tables(current)
    if saved != current:
        for side, description in enumerate((saved, current)):
            for kind in _KINDS:
                for index, label in enumerate(description["kinds"][kind]["labels"]):
                    if _by_index(label):
                        before, after = (label, None) if side == 0 else (None, label)
                        return _fail(kind, index, "ambiguous", before, after)
    try:
        return _match(left, right,
                      lambda kind, index: left_values[kind][index].items(),
                      lambda kind, index: right_values[kind][index].items())
    except KeyError as error:
        return _fail("structure", "", "format", f"axis label not found: {error}", None)


def restore_compatible_state(source: Model, saved: Data, target: Model, current: Data) -> Data:
    """Return new integration arrays; other fields retain Data.replace sharing.

    As for a state archive, run forward before reading derived fields.
    """
    result = check_model_compatibility(source, target)
    if result.difference:
        raise ValueError(result.difference)
    if saved.nenv != current.nenv or saved.dtype != current.dtype:
        raise ValueError("incompatible batch or precision")
    if source.nhistory or target.nhistory or source.nuserdata or target.nuserdata:
        raise ValueError("history and userdata are outside integration archives")
    tails = {"xfrc_applied": (6,), "mocap_pos": (3,), "mocap_quat": (4,)}
    state = {"time": saved.time.copy()}
    for field, key in STATE_AXES.items():
        order = result.indices[key]
        shape = (saved.nenv, len(order), *tails.get(field, ()))
        old, new = getattr(saved, field), getattr(current, field)
        if old.shape != shape or new.shape != shape or old.dtype != new.dtype:
            raise ValueError(f"incompatible state field: {field}")
        state[field] = np.take(old, order, axis=1)
    return current.replace(**state)
