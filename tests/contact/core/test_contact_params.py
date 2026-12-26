# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: static slots and C records.
"""Contact parameters checked against live MuJoCo C contact records.
"""

from dataclasses import FrozenInstanceError, fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core import contact_params
from neuron_sim.contact.core.contact_compact.reference import assemble
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import fixtures as testing

CONTACT_FIELDS = ('includemargin', 'friction', 'solref', 'solreffriction', 'solimp', 'dim')


def _check(params, data, dtype=np.float64):
    by_geom = {}
    for slot, geom in enumerate(params.geom):
        by_geom.setdefault(tuple(sorted(geom)), slot)
    slots = np.array([by_geom[tuple(sorted(geom))] for geom in data.contact.geom], dtype=np.int32)
    testing.assert_fields(
        {f'contact_{name}': getattr(params, name)[slots] for name in CONTACT_FIELDS},
        {f'contact_{name}': getattr(data.contact, name) for name in CONTACT_FIELDS},
        'contact_assemble', dtype=dtype,
    )
    return len(slots)


def _scene(fricmix='max', solmix='average', kind='sphere'):
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco>
        <option fricmix="{fricmix}" solmix="{solmix}"/>
        <worldbody>
          <geom name="floor" type="plane" size="10 10 .1" condim="4"
                friction=".16 .04 .01" solref=".02 1" solimp=".8 .95 .001 .4 2"/>
          <body pos="0 0 .09"><freejoint/>
            <geom name="equal" type="{kind}" size=".1 .1 .1" condim="6" friction=".64 .16 .09"
                  solref=".004 .5" solimp=".2 .6 .005 .7 3"/>
          </body>
          <body pos="1 0 .09"><freejoint/>
            <geom name="higher" size=".1" priority="2" condim="3" friction=".36 .09 .04"
                  solref=".03 .6" solimp=".3 .7 .002 .6 4"/>
          </body>
          <body pos="2 0 .09"><freejoint/>
            <geom name="lower" size=".1" priority="-2" condim="6" friction=".81 .25 .16"
                  solref=".01 .8" solimp=".1 .5 .003 .3 5"/>
          </body>
          <body pos="3 0 .09"><freejoint/>
            <geom name="paired" type="{kind}" size=".1 .1 .1" priority="3"/>
          </body>
        </worldbody>
        <contact>
          <pair geom1="paired" geom2="floor" condim="6" margin=".03" gap=".007"
                friction=".9 .7 .3 .2 .1" solref=".015 .4" solreffriction=".01 .7"
                solimp=".4 .75 .006 .8 3"/>
        </contact>
      </mujoco>''')


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('solmix', ['average', 'series'])
@pytest.mark.parametrize('fricmix', ['max', 'geometric', 'min'])
def test_mixing_and_sources(fricmix, solmix, dtype):
    mjm = _scene(fricmix, solmix)
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    params = make_contact_params(loader.put_model(mjm).cast(dtype))
    assert _check(params, data, dtype) == 4
    for slot, geom in enumerate(params.geom):
        if tuple(geom) == (mjm.geom('floor').id, mjm.geom('paired').id):
            np.testing.assert_array_equal(params.solreffriction[slot], mjm.pair_solreffriction[0].astype(dtype))
        else:
            np.testing.assert_array_equal(params.solreffriction[slot], [0, 0])


@pytest.mark.parametrize('solmix', ['average', 'series'])
@pytest.mark.parametrize('first,second', [
    ((.02, 1), (.004, .5)),
    ((-1000, -15), (-4000, -8)),
    ((.02, 1), (-1000, 0)),
    ((-1000, -15), (.004, .5)),
    ((0, -15), (0, -30)),
    ((0, -15), (.004, .5)),
    ((-1000, -8), (0, -30)),
    ((0, 0), (0, -30)),
    ((.02, -.5), (.004, .8)),
    ((-1000, .5), (.004, .8)),
])
def test_nonstandard_solref(solmix, first, second):
    mjm = _scene(solmix=solmix)
    mjm.geom_solref[mjm.geom('floor').id] = first
    mjm.geom_solref[mjm.geom('equal').id] = second
    mjm.geom_solimp[mjm.geom('floor').id, 0] = 0
    data = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, data)
    mujoco.mj_collision(mjm, data)
    assert _check(make_contact_params(loader.put_model(mjm)), data) == 4


def _distance_scene(explicit, dist, zero=False):
    friction = '0 0 0' if zero else '.2 .03 .01'
    pair = (f'''<contact><pair geom1="floor" geom2="sphere" margin=".09" gap=".02"
                 friction="{'0 0 0 0 0' if zero else '.8 .6 .04 .02 .01'}"/></contact>'''
            if explicit else '')
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><worldbody>
        <geom name="floor" type="plane" size="2 2 .1" margin=".02" gap=".003" friction="{friction}"/>
        <body pos="0 0 {1 + dist}"><freejoint/>
          <geom name="sphere" size="1" priority="2" margin=".04" gap=".007" friction="{friction}"/>
        </body>
      </worldbody>{pair}</mujoco>''')


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('zone', ['active', 'gap', 'outside'])
def test_detection_range_and_includemargin(explicit, zone):
    margin, gap = (.09, .02) if explicit else (.06, .01)
    dist = {'active': margin - .005, 'gap': margin + gap / 2, 'outside': margin + gap + .001}[zone]
    mjm = _distance_scene(explicit, dist)
    model = loader.put_model(mjm)
    params = make_contact_params(model)
    np.testing.assert_array_equal(params.margin, [margin])
    np.testing.assert_array_equal(params.gap, [gap])
    np.testing.assert_array_equal(params.includemargin, params.margin)
    np.testing.assert_array_equal(params.margin + params.gap, [margin + gap])
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    assert data.ncon == int(dist < float(params.margin[0] + params.gap[0]))
    if zone != 'outside':
        assert _check(params, data) == 1
        assert data.contact.exclude[0] == int(zone == 'gap')


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('fricmix', ['max', 'geometric', 'min'])
def test_zero_friction_minmu(explicit, fricmix):
    mjm = _distance_scene(explicit, -.01, zero=True)
    mjm.opt.fricmix = getattr(mujoco.mjtFricMix, f'mjFRICMIX_{fricmix.upper()}')
    mjm.geom_priority[:] = 0
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    params = make_contact_params(loader.put_model(mjm))
    assert _check(params, data) == 1
    np.testing.assert_array_equal(params.friction, np.full((1, 5), mujoco.mjMINMU))
    assert mujoco.mjMINMU > mujoco.mjMINVAL


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_slots_cache_and_immutability(dtype):
    mjm = _scene(kind='box')
    model = loader.put_model(mjm).cast(dtype)
    before = {name: value.copy() for name, value in model.arrays.items()}
    state = loader.make_data(model, 7, dtype)
    state_before = {field.name: getattr(state, field.name).copy() for field in fields(state)
                    if isinstance(getattr(state, field.name), np.ndarray)}
    params = make_contact_params(model)
    layout = make_contact_layout(model)
    assert params is make_contact_params(model)
    assert params is not make_contact_params(loader.put_model(mjm).cast(dtype))
    with pytest.raises(FrozenInstanceError):
        params.margin = np.empty(0)
    widths = {'geom': (2,), 'friction': (5,), 'solref': (2,), 'solreffriction': (2,), 'solimp': (5,)}
    for field in fields(params):
        value = getattr(params, field.name)
        assert value.shape == (layout.ncand, *widths.get(field.name, ()))
        assert value.dtype == (np.int32 if field.name in ('geom', 'dim') else np.dtype(dtype))
        assert not value.flags.writeable
        with pytest.raises(ValueError):
            value.flat[0] = 0
    assert layout.ncand > layout.npair > 0
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            np.testing.assert_array_equal(params.geom[start:start + width], np.tile(layout.pair_geom[pair], (width, 1)))
            np.testing.assert_array_equal(params.dim[start:start + width], np.full(width, layout.pair_dim[pair]))
            for field in fields(params):
                value = getattr(params, field.name)
                np.testing.assert_array_equal(
                    value[start:start + width], np.repeat(value[start:start + 1], width, axis=0)
                )
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    assert _check(params, data, dtype) > 0
    for name, value in before.items():
        np.testing.assert_array_equal(model.arrays[name], value)
    for name, value in state_before.items():
        np.testing.assert_array_equal(getattr(state, name), value)


@pytest.mark.parametrize('disabled', [False, True])
def test_empty(disabled):
    mjm = _scene() if disabled else mujoco.MjModel.from_xml_string('<mujoco/>')
    if disabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    params = make_contact_params(loader.put_model(mjm))
    for field in fields(params):
        assert getattr(params, field.name).shape[0] == 0
        assert not getattr(params, field.name).flags.writeable


@pytest.mark.parametrize('name', ['constraints', 'boxstack', 'primitives'])
def test_public_200_steps(name, record_property):
    mjm = testing.model(name)
    model = loader.put_model(mjm)
    params = make_contact_params(model)
    data = mujoco.MjData(mjm)
    matched = 0
    pairs = set()
    for _ in range(200):
        mujoco.mj_step(mjm, data)
        matched += _check(params, data)
        pairs.update(tuple(sorted(geom)) for geom in data.contact.geom)
    assert matched > 0
    record_property('matched_contacts', matched)
    record_property('matched_pairs', len(pairs))


def scene(dtype, *, prisms=True, second_dim=6):
    surfaces = [f'type="hfield" hfield="{name}"' if prisms else 'type="plane" size="1 1 .25"' for name in ('a', 'b')]
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="a" nrow="2" ncol="2" size="1 1 1 .25"/>
      <hfield name="b" nrow="3" ncol="4" size="1 1 1 .25"/></asset>
      <worldbody><geom name="first" {surfaces[0]}/><geom name="second" {surfaces[1]}/>
        <body><freejoint/><geom name="ball" size=".25"/></body></worldbody>
      <contact><pair geom1="first" geom2="ball" condim="3" margin=".04" gap=".01"
        friction=".8 .7 .6 .5 .4" solref=".02 .9" solreffriction=".03 .6" solimp=".4 .8 .01 .5 2"/>
        <pair geom1="second" geom2="ball" condim="{second_dim}" margin=".06" gap=".02"
        friction=".7 .6 .5 .4 .3" solref=".01 .7" solreffriction=".02 .8" solimp=".3 .7 .02 .6 3"/>
      </contact></mujoco>''')
    for name in ('margin', 'gap', 'friction', 'solref', 'solreffriction', 'solimp'):
        field = getattr(mjm, 'pair_' + name)
        field[:] = field.astype(dtype)
    return mjm, loader.put_model(mjm).cast(dtype)


def prism_layout(model):
    layout = make_contact_layout(model)
    ranges, stop = hfield_sphere_slot_ranges(make_convex(model).hfields, model.geom_dataid[layout.pair_geom[:, 0]])
    assert ranges == (range(2), range(2, 14))
    candidates = {(*layout.pair_geom[pair], layout.pair_dim[pair]): ((pair, slots.start, len(slots)),)
                  for pair, slots in reversed(list(enumerate(ranges)))}
    return replace(layout, candidates=candidates, ncand=stop, contact_dim=np.repeat(layout.pair_dim, [2, 12]),
                   families=(replace(layout.families[0], slots=slice(0, stop)),))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('prisms', [True, False], ids=['per-prism', 'equal-width'])
def test_pair_slots(dtype, prisms, monkeypatch):
    mjm, model = scene(dtype, prisms=prisms)
    if prisms:
        layout = prism_layout(model)
        monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
        owners = [0] * 2 + [1] * 12
    else:
        owners = [0, 1]
    params = contact_params.make_contact_params(model)
    boundary = owners.index(1)
    np.testing.assert_array_equal(params.geom[boundary], [1, 2])
    np.testing.assert_array_equal(params.geom, [[pair, 2] for pair in owners])
    np.testing.assert_array_equal(params.dim, mjm.pair_dim[owners])
    names = ('includemargin', 'friction', 'solref', 'solreffriction', 'solimp')
    got = {'contact_' + name: getattr(params, name) for name in names}
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    rows = {tuple(geom): row for row, geom in enumerate(data.contact.geom)}
    reference_rows = [rows[pair, 2] for pair in owners]
    want = {'contact_' + name: getattr(data.contact, name)[reference_rows] for name in names}
    testing.assert_fields(got, want, 'contact_assemble', dtype=dtype)
    testing.assert_fields(dict(contact_includemargin=params.margin, contact_dist=params.gap),
                          dict(contact_includemargin=mjm.pair_margin[owners], contact_dist=mjm.pair_gap[owners]),
                          'contact_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_assemble_slot_two(dtype, monkeypatch):
    _, model = scene(dtype, second_dim=3)
    layout = prism_layout(model)
    monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
    dist = np.ones((1, 14), dtype)
    dist[0, 2] = -0.25
    result = assemble(layout, contact_params.make_contact_params(model), dist, np.zeros((1, 14, 3), dtype),
                      np.zeros((1, 14, 3, 3), dtype), np.array([[False, True]]))
    np.testing.assert_array_equal(result['ncon'], [1])
    np.testing.assert_array_equal(result['contact_overflow'], [0])
    active = result['contact_cand'] >= 0
    np.testing.assert_array_equal(result['contact_cand'][active], [2])
    np.testing.assert_array_equal(result['contact_geom'][active], [[1, 2]])
