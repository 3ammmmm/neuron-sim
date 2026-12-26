# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Selective draws, persistent geom overrides and first-contact row checks."""
# Contact reference: MuJoCo 4.1.0 src/engine/engine_collision_driver.c via mj_forward.

from copy import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import flags
from tests.support.cases.material_step_reference import ROWS, TABLE, metrics, mjref
from tests.io.randomization.test_randomize_step import _word

FIELDS = ('geom_friction', 'geom_solref', 'geom_solimp')
WIDTH = 37
CHANNEL = 51
SPAN = (.5, .03125, .0078125, .015625, .25, .125, .0625, .015625, .25, 1)
XML = '''<mujoco>
  <option gravity="0 0 0" timestep=".00390625" cone="elliptic" jacobian="dense" fricmix="geometric"/>
  <custom><numeric name="max_contact_points" data="1"/></custom>
  <default><geom solimp=".625 .875 .02 .375 2" solref=".03125 .75"/></default>
  <worldbody>
    <geom type="plane" size="4 4 .1" friction=".25 .025 .005" contype="1" conaffinity="2"/>
    <body><joint type="slide" axis="0 0 1"/>
      <geom size=".125" mass="1" friction=".5 .04 .008" contype="2" conaffinity="1"/></body>
    <body pos="1 0 0"><joint type="slide" axis="0 0 1"/>
      <geom size=".125" mass="2" friction=".875 .06 .01" contype="2" conaffinity="1"/></body>
  </worldbody></mujoco>'''


@dataclass(frozen=True)
class Frame:
    name: str
    selected: np.ndarray
    slots: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    record: dict
    tables: dict


def initialize(nenv, dtype=np.float32, seed=2978):
    model = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    rows = np.arange(nenv, dtype=np.uint32)
    source = dict(seed=seed, channel=CHANNEL, env_ids=71 + 1031 * rows[::-1], episodes=rows % 5,
                  counts=np.resize(np.array([2**64 - 8, 31, 2**32 - 1], np.uint64), nenv))
    return model, source


def events(nenv, dtype):
    """One compacted slot. The two balls never collide with one another."""
    rows = np.arange(nenv)
    all_rows = np.ones(nenv, bool)
    both = np.ones((nenv, 3), bool)
    partial = np.column_stack((rows % 3 != 1, rows % 3 != 2, rows % 2 == 0))
    near = .125 - 1 / 16384
    speed = np.resize(np.array([-2, -.125, 0, .5, -1, -3, -1.5], dtype), nenv)
    velocity = np.column_stack((speed, 2 * speed))
    for name, selected, slots, heights in (
        ('initial', all_rows, both, (near, .25)),
        ('fixed', rows % 4 != 3, partial, (near, .25)),
        ('switch', rows % 3 != 2, both, (.25, near)),
        ('hold', ~all_rows, ~both, (.25, near)),
        ('empty', all_rows, partial, (.25, .25)),
        ('tie', ~all_rows, ~both, (near, near)),
        ('deeper', all_rows, both, (near, .124)),
    ):
        yield name, selected.copy(), slots.copy(), np.tile(np.array(heights, dtype), (nenv, 1)), velocity.copy()


def frames(nenv, dtype=np.float32, seed=2978):
    """Expected native record and installed tables, independent of the engine trace."""
    model, source = initialize(nenv, dtype, seed)
    counts = source['counts']
    words = np.zeros((nenv, WIDTH), np.uint32)
    base = np.concatenate([getattr(model, name) for name in FIELDS], axis=1).astype(dtype)
    tables = {name: np.tile(getattr(model, name).astype(dtype), (nenv, 1, 1)) for name in FIELDS}
    tables['geom_material'] = np.zeros((nenv, 3, 2), dtype)
    for name, selected, slots, qpos, qvel in events(nenv, dtype):
        for row in np.flatnonzero(selected):
            words[row] = [_word(source, row, offset) for offset in range(WIDTH)]
        counts[selected] += np.uint64(WIDTH)
        unit = (words >> 8).astype(dtype) / dtype(2**24) if dtype == np.float32 else words / 2**32
        offsets = unit[:, :30].reshape(nenv, 3, 10) * np.array(SPAN, dtype)
        sampled = dict(zip(FIELDS, np.split(base + offsets, (3, 5), axis=2), strict=True))
        bounce = .25 + .5 * unit[:, 30:36].reshape(nenv, 3, 2)
        chosen = selected[:, None] & slots
        for field, values in dict(**sampled, geom_material=bounce).items():
            tables[field][chosen] = values[chosen]
        record = dict(seed=np.full(nenv, seed, np.uint32), channel=np.full(nenv, CHANNEL, np.uint32),
                      env_ids=source['env_ids'].copy(), episodes=source['episodes'].copy(), counts=counts.copy(),
                      words=words.copy(), history_start=counts - np.uint64(WIDTH), history_valid=np.ones(nenv, bool),
                      applied=selected.copy(), bad=np.zeros(nenv, bool), material_offset=offsets, **sampled)
        mapping = np.tile(np.arange(3, dtype=np.int32), (nenv, 1))
        installed = dict(env_ids=record['env_ids'].copy(), selected=chosen, restore=np.zeros(nenv, bool),
                         geom_source=mapping, material_slot=mapping.copy(),
                         **{key: value.copy() for key, value in tables.items()})
        yield Frame(name, selected, slots, qpos, qvel, record, installed)


def _check(actual, expected):
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=name)
        else:
            bound = 16 * np.finfo(target.dtype).eps * (1 + abs(target.astype(float)))
            assert np.all(abs(value.astype(float) - target) <= bound), name


def _contact(model, frame, env, got):
    dtype = frame.qpos.dtype
    for field in FIELDS:
        getattr(model, field)[:] = frame.tables[field][env]
    state = mujoco.MjData(model)
    state.qpos[:], state.qvel[:] = frame.qpos[env], frame.qvel[env]
    mujoco.mj_forward(model, state)
    contacts = mjref.contacts(model, state)
    replay = metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, contacts)
    match = metrics.match_contacts(model, [contacts], got, 'contact_assemble', TABLE, dtype.name, dtype,
                                   params=True, pointwise=dtype == np.float64, replay=[replay])
    for report in match.results:
        assert report.ok, report.line()
    assert got['ncon'][0] == len(match.slot_to_mj[0]) == min(state.ncon, 1)
    dropped = max(state.ncon - 1, 0)
    assert got['flags'][0] == (dropped << flags.bit('CONTACT_OVERFLOW'))
    counters = np.zeros_like(got['overflow_count'])
    counters[0, flags.counter_index('contact_overflow')] = dropped
    np.testing.assert_array_equal(got['overflow_count'], counters)
    np.testing.assert_array_equal(got['efc_active'], np.full((1, 3), bool(state.ncon)))
    rows = mjref.efc(model, state, carried=True)
    coefficient = threshold = speed = target = 0.
    if state.ncon:
        index = match.slot_to_mj[0][0]
        depth = contacts['dist']
        best = np.argmin(depth)
        if dtype == np.float64:
            assert index == best, 'C contact order'
        else:
            assert depth[index] - depth[best] <= 16 * np.finfo(dtype).eps * abs(depth[best]), 'depth tie'
        first, second = contacts['geom'][index]
        assert got['contact_cand'][0, 0] == second - 1, 'contact_cand'
        left, right = frame.tables['geom_material'][env, [first, second]].astype(float)
        coefficient, threshold = left[0] * right[0], max(left[1], right[1])
        speed = state.qvel[second - 1]
        if speed < -threshold:
            target = -speed * coefficient
            normal = state.contact[index].efc_address
            floor = (target - speed) / model.opt.timestep
            if floor > rows['aref'][normal]:
                rows['aref'][normal] = floor
                _check({'efc_aref': got['efc_aref'][:, :1]}, {'efc_aref': np.array([[floor]], dtype)})
    else:
        assert got['contact_cand'][0, 0] == -1
    for name, value in dict(restitution=coefficient, threshold=threshold, normal_velocity=speed,
                            restitution_target=target).items():
        _check(got, {name: np.array([[value]], dtype)})
        if not value:
            assert got[name][0, 0] == 0, name
    checks = metrics.match_rows(model, [rows], [contacts], got, match, 'constraint_assemble', TABLE,
                                dtype.name, dtype, fields=ROWS)
    for report in checks:
        assert report.ok, report.line()


def check_frame(model, frame, *, record, tables, output, previous=None):
    """Check an observation; previous is the preceding actual override table."""
    _check(record, frame.record)
    _check(tables, frame.tables)
    if previous is not None:
        held = ~frame.tables['selected']
        for field in (*FIELDS, 'geom_material'):
            assert tables[field][held].tobytes() == previous[field][held].tobytes(), field
    model = copy(model)
    assert output['contact_cand'].shape == (len(frame.selected), 1)
    for env in range(len(frame.selected)):
        _contact(model, frame, env, {name: value[env:env + 1] for name, value in output.items()})
