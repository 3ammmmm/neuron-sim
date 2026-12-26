# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: equality row replay tests.
import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_constraint import make_constraint_layout

FIELDS = ("cacc", "cfrc_ext", "cfrc_int")
WIDTH = {"connect": 3, "weld": 6}
BOTH = ("connect", "weld")


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[BOTH, BOTH[::-1]], ids=["connect-first", "weld-first"])
def tree(request):
    constraints = {
        "connect": '<connect name="connect" body1="hub" anchor=".25 -.125 .375"/>',
        "weld": '<weld name="weld" body1="hub" anchor="-.25 .5 .125" torquescale="1.5"/>',
    }
    return mujoco.MjModel.from_xml_string(f"""<mujoco>
      <default><geom contype="0" conaffinity="0" size=".125" mass="1"/></default>
      <worldbody>
        <body name="root"><joint type="slide" axis="1 0 0"/><geom/>
          <body name="hub" pos="0 .5 .25"><joint axis="0 0 1"/><geom/>
            <body name="tip" pos=".5 0 -.25"><joint axis="0 1 0"/><geom pos=".25 .125 0"/></body>
          </body>
        </body>
      </worldbody>
      <equality>{''.join(constraints[name] for name in request.param)}</equality>
    </mujoco>""")


def solve(tree, state, active, dtype, direction):
    state.qpos[:] = direction * np.array([.08, -.23, .31], dtype=dtype)
    state.qvel[:] = direction * np.array([-.35, .42, -.67], dtype=dtype)
    for name in BOTH:
        state.eq_active[tree.equality(name).id] = name in active
    mujoco.mj_forward(tree, state)
    assert state.ncon == 0 and state.nefc == state.ne == sum(WIDTH[name] for name in active)
    assert np.all(state.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    assert state.qvel[-1] and state.qacc[-1]
    for field in ("qacc", "efc_force", "cdof", "cdof_dot", "cinert", "cvel", "xpos", "xmat", "xquat", "subtree_com"):
        values = getattr(state, field)
        values[:] = values.astype(dtype)
    rows = {}
    for name, width in WIDTH.items():
        indices = np.flatnonzero(state.efc_id == tree.equality(name).id)
        if name not in active:
            assert not indices.size
            continue
        start = indices[0]
        rows[name] = slice(start, start + width)
        np.testing.assert_array_equal(indices, np.arange(start, start + width))
        force = state.efc_force[rows[name]]
        assert force[:3].any()
        if name == "weld":
            assert force[3:].any()
    return rows


def check_wrenches(tree, state, rows, result, env):
    hub = tree.body("hub").id
    tip = tree.body("tip").id
    child = state.cfrc_int[tip]
    assert child.any() and np.any(state.cacc[tip] != state.cacc[hub])
    for body in (tip, hub, tree.body("root").id, 0):
        error = result.cfrc_int[env, body] - state.cfrc_int[body]
        assert np.linalg.norm(error) < np.linalg.norm(error + child)
    external = result.cfrc_ext[env, hub]
    if not rows:
        np.testing.assert_array_equal(result.cfrc_ext[env], 0)
        return
    parts = []
    for group in rows.values():
        isolated = copy.copy(state)
        isolated.efc_force[:] = 0
        isolated.efc_force[group] = state.efc_force[group]
        mujoco.mj_rnePostConstraint(tree, isolated)
        part = isolated.cfrc_ext[hub]
        assert part[:3].any() and part[3:].any()
        parts.append(part.copy())
    total = state.cfrc_ext[hub]
    assert total[:3].any() and total[3:].any()
    for part in [*parts, total]:
        for components in (slice(3), slice(3, 6)):
            error = (external - total)[components]
            assert np.linalg.norm(error) < np.linalg.norm(error + part[components])
        for body in (hub, tree.body("root").id, 0):
            error = result.cfrc_int[env, body] - state.cfrc_int[body]
            assert np.linalg.norm(error) < np.linalg.norm(error + part)
            assert np.linalg.norm(error) < np.linalg.norm(error - part)


def check_frame(tree, model, states, groups, dtype, previous=None):
    data = loader.put_data(tree, states, model, dtype)
    layout = make_constraint_layout(model)
    for env, (state, rows) in enumerate(zip(states, groups, strict=True)):
        np.testing.assert_array_equal(data.qacc[env], state.qacc)
        for name in BOTH:
            slots = np.flatnonzero(layout.efc_id == tree.equality(name).id)
            assert slots.size == WIDTH[name]
            np.testing.assert_array_equal(data.efc_active[env, slots], name in rows)
            if name in rows:
                np.testing.assert_array_equal(data.efc_force[env, slots], state.efc_force[rows[name]])
        mujoco.mj_rnePostConstraint(tree, state)
    if previous is not None:
        stale = np.where(data.efc_active, data.efc_force, previous.efc_force)
        assert stale[~data.efc_active].any()
        data = data.replace(efc_force=stale, **{name: getattr(previous, name) for name in FIELDS})
    result = run_segment(model, data, "rne_postconstraint", device="reference")
    got = {name: getattr(result, name) for name in FIELDS}
    want = {name: np.stack([getattr(state, name) for state in states]) for name in FIELDS}
    testing.assert_fields(got, want, "rne_postconstraint", dtype=dtype)
    if previous is not None:
        for name in ("cfrc_ext", "cfrc_int"):
            current_error = np.linalg.norm(got[name] - want[name], axis=(1, 2))
            stale_error = np.linalg.norm(got[name] - getattr(previous, name), axis=(1, 2))
            assert np.all(current_error < stale_error)
    for env, (state, rows) in enumerate(zip(states, groups, strict=True)):
        check_wrenches(tree, state, rows, result, env)
    return result


@pytest.mark.parametrize("active", [BOTH, ("connect",), ("weld",), ()], ids=["both", "connect", "weld", "off"])
def test_tree(tree, dtype, active):
    state = mujoco.MjData(tree)
    rows = solve(tree, state, active, dtype, 1)
    check_frame(tree, loader.put_model(tree), [state], [rows], dtype)


@pytest.mark.parametrize("keep_last", [True, False], ids=["shift", "disable"])
def test_swap(tree, dtype, keep_last):
    model = loader.put_model(tree)
    states = [mujoco.MjData(tree) for _ in range(2)]
    last = tree.equality(1).name
    modes = [BOTH, (last,) if keep_last else ()]
    previous = None
    for frame in range(2):
        groups = [solve(tree, state, active, dtype, 1 - 2 * env)
                  for env, (state, active) in enumerate(zip(states, modes, strict=True))]
        if keep_last:
            assert groups[frame][last].start == WIDTH[tree.equality(0).name]
            assert groups[1 - frame][last].start == 0
        previous = check_frame(tree, model, states, groups, dtype, previous)
        modes.reverse()
