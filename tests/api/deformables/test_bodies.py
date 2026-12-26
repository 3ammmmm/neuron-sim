"""Deformable body records: point selectors, the body record, solver views and deferred Options."""

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from neuron_sim.deformables import bodies
from neuron_sim.deformables.bodies import (
    KINDS,
    Built,
    DeferredOptions,
    DeformableBody,
    SliceView,
    View,
    check_devices,
    select,
)
from neuron_sim.errors import SceneError, ShapeError
from neuron_sim.ops.operator import Use

POINTS = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 1.0],
    [0.5, 0.5, 0.5],
])


# ------------------------------------------------------------------------------------------------ select

def test_kinds():
    assert KINDS == ("mpm", "sph", "pbd", "fem", "cloth", "cable")


def test_select_none_picks_nothing():
    mask = select(None, POINTS, "pin")
    assert mask.dtype == np.bool_ and mask.shape == (5,) and not mask.any()


def test_select_boolean_mask_is_copied():
    given = np.array([True, False, False, True, False])
    mask = select(given, POINTS, "pin")
    assert mask.tolist() == given.tolist()
    mask[0] = False
    assert given[0]


def test_select_boolean_list():
    assert select([False, True, False, False, False], POINTS, "pin").tolist() == [False, True, False, False, False]


def test_select_indices_negative_and_repeated():
    assert select([0, -1, 0], POINTS, "pin").tolist() == [True, False, False, False, True]


def test_select_single_index():
    assert select(np.int64(2), POINTS, "pin").tolist() == [False, False, True, False, False]
    assert select(3, POINTS, "pin").tolist() == [False, False, False, True, False]


def test_select_callable_gets_a_float_copy():
    seen = []

    def pick(points):
        seen.append(points)
        points[:] = 0.0                 # a copy: the caller's points are not touched
        return np.array([False, False, False, True, True])

    mask = select(pick, POINTS.astype(np.float32), "pin")
    assert mask.tolist() == [False, False, False, True, True]
    assert seen[0].dtype == np.float64 and seen[0].shape == (5, 3)
    assert POINTS[3, 0] == 1.0


def test_select_lambda_on_coordinates():
    mask = select(lambda p: p[:, 0] > 0.75, POINTS, "pin")
    assert mask.tolist() == [False, True, False, True, False]


def test_select_box_is_inclusive():
    mask = select(((0.5, 0.5, 0.5), (1.0, 1.0, 1.0)), POINTS, "attach to 'arm'")
    assert mask.tolist() == [False, False, False, True, True]


def test_select_box_with_integer_corners():
    mask = select(np.array([[0, 0, 0], [1, 1, 0]]), POINTS, "pin")
    assert mask.tolist() == [True, True, True, False, False]


@pytest.mark.parametrize("selector, words", [
    (np.array([True, False]), "shape (5,)"),
    ([7], "out of range"),
    ([-6], "out of range"),
    ("all", "string"),
    ([0.5, 1.5], "dtype"),
    (((1, 1, 1), (0, 0, 0)), "lower corner"),
    (((0, 0, np.nan), (1, 1, 1)), "finite"),
    (((2, 2, 2), (3, 3, 3)), "picks no point"),
    ([], "picks no point"),
    (np.zeros(5, dtype=bool), "picks no point"),
    (lambda p: np.ones(5), "boolean array"),
    (lambda p: np.ones(4, dtype=bool), "boolean array"),
    (object(), "expected"),
])
def test_select_refusals_name_what(selector, words):
    with pytest.raises(SceneError, match="^pin") as error:
        select(selector, POINTS, "pin")
    assert words in str(error.value)


def test_select_ragged_box_is_refused():
    with pytest.raises(SceneError, match="pin"):
        select(((0, 0, 0), (1, 1)), POINTS, "pin")


def test_select_needs_points_of_shape_n_3():
    with pytest.raises(SceneError, match=r"\(n, 3\)"):
        select(None, np.zeros((4, 2)), "pin")


# ------------------------------------------------------------------------------------------------ records

def _geometry(n=5):
    return SimpleNamespace(points=POINTS[:n].copy(), edges=None, faces=None, tets=None)


def test_body_defaults_and_read_only_arrays():
    body = DeformableBody("fem", "beam", 0, _geometry(), object())
    assert body.count == 5
    assert body.pin.dtype == np.bool_ and body.pin.shape == (5,) and not body.pin.any()
    assert body.velocity.tolist() == [0.0, 0.0, 0.0]
    assert body.attach == () and body.couple is None and body.domain is None
    assert isinstance(body.options, MappingProxyType)
    with pytest.raises(ValueError):
        body.pin[0] = True
    with pytest.raises(ValueError):
        body.velocity[0] = 1.0


def test_body_keeps_its_fields():
    pin = np.array([True, False, False, False, False])
    mask = np.array([False, True, True, False, False])
    body = DeformableBody("mpm", "jelly", 2, _geometry(), "material", velocity=(0, 0, 1), pin=pin,
                          attach=((mask, "arm"),), couple=["arm", "box"],
                          domain=((-1, -1, 0), (1, 1, 2)), options={"grid_spacing": 0.1})
    assert body.index == 2 and body.material == "material"
    assert body.pin.tolist() == pin.tolist()
    assert body.attach[0][1] == "arm" and body.attach[0][0].tolist() == mask.tolist()
    assert body.couple == ("arm", "box")
    assert body.domain[0].tolist() == [-1.0, -1.0, 0.0] and body.domain[1].tolist() == [1.0, 1.0, 2.0]
    assert body.options["grid_spacing"] == 0.1
    pin[1] = True
    assert not body.pin[1]


@pytest.mark.parametrize("change, words", [
    ({"kind": "jelly"}, "unknown deformable kind"),
    ({"name": ""}, "name"),
    ({"index": -1}, "index"),
    ({"geometry": SimpleNamespace(points=np.zeros((4, 2)))}, "points"),
    ({"velocity": (0, 0)}, "velocity"),
    ({"pin": np.ones(4, dtype=bool)}, "pin"),
    ({"attach": ((np.ones(5, dtype=bool), ""),)}, "attachment"),
    ({"couple": "some"}, "couple"),
    ({"domain": ((0, 0, 0), (0, 1, 1))}, "domain"),
])
def test_body_refusals(change, words):
    arguments = {"kind": "pbd", "name": "body", "index": 0, "geometry": _geometry(), "material": None, **change}
    with pytest.raises(SceneError, match=words):
        DeformableBody(**arguments)


def test_built_freezes_its_containers():
    view = View("fem", 3)
    built = Built([1, 2], {"beam": view})
    assert built.options == (1, 2)
    assert built.views["beam"] is view
    assert built.coupled is False and built.warmup is True
    with pytest.raises(TypeError):
        built.views["other"] = view


# ------------------------------------------------------------------------------------------------ devices

class _HostOnly:
    devices = ("cpu", "simulator")
    weight_devices = ("cpu",)
    model = "host model"


def test_check_devices_uses_the_public_device_names():
    body = DeformableBody("fem", "beam", 0, _geometry(), _HostOnly())
    for code in ("reference", "sim"):
        check_devices([body], SimpleNamespace(device=code))
    with pytest.raises(SceneError, match=r"^fem body 'beam': _HostOnly \(host model\) does not run on device "
                                         r"'trainium'; it runs on 'cpu', 'simulator'\. Use the cpu\.$"):
        check_devices([body], SimpleNamespace(device="trn"), hint="Use the cpu.")


def test_check_devices_takes_another_list_and_a_hint_function():
    body = DeformableBody("cloth", "sheet", 0, _geometry(), _HostOnly())
    check_devices([body], SimpleNamespace(device="sim"))
    with pytest.raises(SceneError, match="it runs on 'cpu'. sheet has weight"):
        check_devices([body], SimpleNamespace(device="sim"), devices="weight_devices",
                      hint=lambda item: f"{item.name} has weight")


# ------------------------------------------------------------------------------------------------ views

def test_base_view_reads_and_writes_nothing():
    view = View("cable", 4)
    assert view.count == 4
    assert view.after_step(None) is None
    assert view.needs_after_step is False
    for call in (lambda: view.positions(None, np.arange(1)), lambda: view.velocities(None, np.arange(1)),
                 lambda: view.set_positions(None, np.zeros((1, 4, 3)), np.arange(1)),
                 lambda: view.set_velocities(None, np.zeros((1, 4, 3)), np.arange(1))):
        with pytest.raises(NotImplementedError, match="^cable"):
            call()


class _Solver:
    """A topic solver handle on a dictionary of whole-batch fields."""

    def __init__(self, **fields):
        self.fields = {name: np.array(value) for name, value in fields.items()}
        self.writes = []

    def read(self, *names, env_ids=None):
        ids = slice(None) if env_ids is None else np.asarray(env_ids)
        return {name: self.fields[name][ids].copy() for name in names}

    def write(self, env_ids=None, **fields):
        assert env_ids is None
        self.writes.append(fields)
        self.fields.update({name: np.array(value) for name, value in fields.items()})


def _sim(solver, topic="fem"):
    def get(name):
        assert name == topic
        return solver

    return SimpleNamespace(dtype=np.float32, solver=get)


def _field(nenv=3, n=6, seed=0):
    return np.random.default_rng(seed).normal(size=(nenv, n, 3))


def test_slice_view_reads_its_rows_in_the_sim_dtype():
    position, velocity = _field(seed=1), _field(seed=2)
    solver = _Solver(position=position, velocity=velocity)
    view = SliceView("fem", "fem", "position", "velocity", [4, 1, 2])
    sim = _sim(solver)
    got = view.positions(sim, np.array([2, 0]))
    assert got.dtype == np.float32 and got.shape == (2, 3, 3)
    np.testing.assert_allclose(got, position[[2, 0]][:, [4, 1, 2]].astype(np.float32))
    np.testing.assert_allclose(view.velocities(sim, np.arange(3)), velocity[:, [4, 1, 2]].astype(np.float32))
    assert view.count == 3 and view.index.shape == (3, 1)


def test_slice_view_solver_write_replaces_only_its_rows():
    position = _field()
    solver = _Solver(position=position.copy(), velocity=_field(seed=3))
    view = SliceView("fem", "fem", "position", "velocity", [5, 0], write="solver")
    values = np.full((2, 2, 3), 7.0, dtype=np.float32)
    view.set_positions(_sim(solver), values, np.array([2, 0]))
    assert len(solver.writes) == 1 and set(solver.writes[0]) == {"position"}
    expected = position.copy()
    expected[np.ix_([2, 0], [5, 0])] = 7.0
    np.testing.assert_array_equal(solver.fields["position"], expected)
    assert solver.fields["position"].dtype == position.dtype


def test_slice_view_state_write_uses_the_stored_name(monkeypatch):
    velocity = _field()
    solver = _Solver(position=_field(seed=4), velocity=velocity.copy())
    calls = []

    def qualified(sim, topic, fields):
        calls.append(("qualified", topic, tuple(fields)))
        return {f"q_{name}": value for name, value in fields.items()}

    def write_state(sim, **fields):
        calls.append(("write_state", fields))

    monkeypatch.setattr(bodies.attach, "qualified", qualified)
    monkeypatch.setattr(bodies.attach, "write_state", write_state)
    view = SliceView("pbd", "pbd", "position", "velocity", [1, 3], write="state",
                     stored={"velocity": "pbd_velocity"})
    view.set_velocities(_sim(solver, "pbd"), np.ones((1, 2, 3)), np.array([1]))
    assert calls[0] == ("qualified", "pbd", ("pbd_velocity",))
    written = calls[1][1]["q_pbd_velocity"]
    expected = velocity.copy()
    expected[1, [1, 3]] = 1.0
    np.testing.assert_array_equal(written, expected)
    assert solver.writes == []


def test_slice_view_without_writes_gives_the_reason():
    solver = _Solver(position=_field(), velocity=_field())
    view = SliceView("cable", "fem", "position", "velocity", [0], write=None,
                     reason="a cable frame carries its positions; rebuild the scene instead")
    with pytest.raises(NotImplementedError, match="rebuild the scene instead"):
        view.set_positions(_sim(solver), np.zeros((1, 1, 3)), np.array([0]))
    assert solver.writes == []


def test_slice_view_without_a_velocity_field():
    solver = _Solver(position=_field())
    view = SliceView("cloth", "fem", "position", None, [0, 1])
    with pytest.raises(NotImplementedError, match="velocities"):
        view.velocities(_sim(solver), np.arange(3))


def test_slice_view_checks_the_value_shape():
    solver = _Solver(position=_field(), velocity=_field())
    view = SliceView("fem", "fem", "position", "velocity", [0, 1])
    with pytest.raises(ShapeError, match=r"\(1, 2, 3\)"):
        view.set_positions(_sim(solver), np.zeros((1, 3, 3)), np.array([0]))
    assert solver.writes == []


def test_slice_view_node_axis_behind_another_axis():
    snapshot = np.random.default_rng(5).normal(size=(2, 3, 4, 3))          # env, cable, node, xyz
    solver = _Solver(position=snapshot.copy(), velocity=snapshot.copy())
    index = np.array([[1, 0], [1, 1], [1, 2]])                             # cable 1, nodes 0..2
    view = SliceView("cable", "fem", "position", "velocity", index, axis=2)
    sim = _sim(solver)
    np.testing.assert_allclose(view.positions(sim, np.arange(2)), snapshot[:, 1, :3].astype(np.float32))
    view.set_velocities(sim, np.zeros((1, 3, 3)), np.array([1]))
    expected = snapshot.copy()
    expected[1, 1, :3] = 0.0
    np.testing.assert_array_equal(solver.fields["velocity"], expected)


def test_slice_view_flat_index_with_a_unit_axis():
    field = np.random.default_rng(6).normal(size=(2, 1, 5, 3))
    solver = _Solver(position=field, velocity=field)
    view = SliceView("fem", "fem", "position", "velocity", [3, 4], axis=2)
    np.testing.assert_allclose(view.positions(_sim(solver), np.arange(2)), field[:, 0, [3, 4]].astype(np.float32))
    wide = _Solver(position=np.zeros((2, 2, 5, 3)), velocity=np.zeros((2, 2, 5, 3)))
    with pytest.raises(RuntimeError, match="length 1"):
        view.positions(_sim(wide), np.arange(2))


def test_slice_view_index_beyond_the_field():
    solver = _Solver(position=_field(n=3), velocity=_field(n=3))
    view = SliceView("fem", "fem", "position", "velocity", [0, 3])
    with pytest.raises(RuntimeError, match="out of range"):
        view.positions(_sim(solver), np.arange(3))


@pytest.mark.parametrize("arguments, words", [
    ({"index": [0.5]}, "integers"),
    ({"index": [-1]}, "nonnegative"),
    ({"index": np.zeros((2, 2), dtype=int)}, "shape"),
    ({"axis": 0}, "axis"),
    ({"write": "data"}, "write"),
])
def test_slice_view_refuses_bad_arguments(arguments, words):
    base = {"kind": "fem", "topic": "fem", "position_field": "position", "velocity_field": "velocity",
            "index": [0], **arguments}
    with pytest.raises(ValueError, match=words):
        SliceView(**base)


# ------------------------------------------------------------------------------------------------ deferred

class _Real:
    def __init__(self, topic, terms=(), links=()):
        self.topic, self.terms, self.links = topic, terms, links
        self.attached = []

    def attach(self, sim):
        self.attached.append(sim)
        return "attachment"


def test_deferred_options_build_and_attach():
    made = []
    real = _Real("mpm", terms=(Use("mpm_gravity", acceleration=np.array([0.0, 0.0, -9.81])),))

    def make(sim):
        made.append(sim)
        return real

    deferred = DeferredOptions("mpm", make, terms=(Use("mpm_gravity", acceleration=np.array([0.0, 0.0, -9.81])),))
    assert deferred.real is None and deferred.links == ()
    sim = object()
    assert deferred.attach(sim) == "attachment"
    assert made == [sim] and real.attached == [sim] and deferred.real is real


def test_deferred_options_topic_mismatch():
    deferred = DeferredOptions("mpm", lambda sim: _Real("sph"))
    with pytest.raises(RuntimeError, match="topic 'sph'"):
        deferred.attach(object())
    assert deferred.real is None


@pytest.mark.parametrize("announced, built", [
    (("cloth_mass_load",), ()),
    ((), ("cloth_mass_load",)),
    (("cloth_mass_load",), ("cloth_wind",)),
    ((Use("cloth_mass_load", density=0.2),), (Use("cloth_mass_load", density=0.3),)),
    ((Use("cloth_mass_load", density=0.2),), (Use("cloth_mass_load", traction=0.2),)),
])
def test_deferred_options_terms_mismatch(announced, built):
    deferred = DeferredOptions("cloth", lambda sim: _Real("cloth", terms=built), terms=announced)
    with pytest.raises(RuntimeError, match="terms"):
        deferred.attach(object())


def test_deferred_options_name_and_use_without_constants_agree():
    deferred = DeferredOptions("cloth", lambda sim: _Real("cloth", terms=(Use("cloth_mass_load"),)),
                               terms=("cloth_mass_load",))
    assert deferred.attach(object()) == "attachment"


def _link(*topics, joined=False):
    return SimpleNamespace(topics=topics, joined=joined)


def test_deferred_coupling_links_compare_as_pairs():
    real = _Real("coupling", links=(_link("rigid", "mpm"),))
    deferred = DeferredOptions("coupling", lambda sim: real, links=(_link("mpm", "rigid"),))
    assert deferred.attach(object()) == "attachment"


@pytest.mark.parametrize("built", [
    (),
    (SimpleNamespace(topics=("sph", "rigid"), joined=False),),
    (SimpleNamespace(topics=("mpm", "rigid"), joined=True),),
    (SimpleNamespace(topics=("mpm", "rigid"), joined=False), SimpleNamespace(topics=("fem", "pbd"), joined=True)),
])
def test_deferred_coupling_links_mismatch(built):
    deferred = DeferredOptions("coupling", lambda sim: _Real("coupling", links=built),
                               links=(_link("mpm", "rigid"),))
    with pytest.raises(RuntimeError, match="links"):
        deferred.attach(object())


def test_deferred_options_with_real_links():
    from neuron_sim.coupling.solver import Link

    real = _Real("coupling", links=(Link("rigid", "mpm", values={}, axes={}, local_anchor=np.zeros(3)),))
    deferred = DeferredOptions("coupling", lambda sim: real, links=(Link("mpm", "rigid"),))
    assert deferred.attach(object()) == "attachment"


def test_deferred_options_argument_checks():
    with pytest.raises(TypeError, match="callable"):
        DeferredOptions("mpm", None)
    with pytest.raises(ValueError, match="links"):
        DeferredOptions("mpm", lambda sim: None, links=(_link("mpm", "rigid"),))
