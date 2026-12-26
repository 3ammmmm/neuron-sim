"""Independent pair/slot witnesses for static identity and final contact lookup."""

from dataclasses import replace
from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.contact_candidate_identity import FinalContact, Source, build
from neuron_sim.runtime.layout_contact import make_contact_layout

SOURCES = (
    Source('first', 'plane_sphere', 0, (1, 3), 0),
    Source('first', 'plane_capsule', 1, (1, 2), 0),
    Source('first', 'plane_capsule', 1, (1, 2), 1),
    Source('first', 'sphere_sphere', 2, (0, 3), 0),
)


def scene(cap=None):
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="ball" size=".1"/><geom name="ground" type="plane" size="1 1 .1"/>
        <body pos="0 0 .09"><freejoint/>
          <geom name="bar" type="capsule" size=".1 .3"/><geom name="other" size=".1"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="other" geom2="ground" condim="3"/>
        <pair geom1="bar" geom2="ground" condim="3"/>
        <pair geom1="other" geom2="ball" condim="{1 if cap is None else 3}"/>
      </contact>
    </mujoco>''')


@pytest.fixture(scope='module')
def capped():
    return build(loader.put_model(scene(2)), 'first')


def geometry(cand):
    return np.array([[SOURCES[code].geom if code >= 0 else (9, 9) for code in row] for row in cand], np.int32)


def test_declared_codes_and_stage(capped):
    assert capped.sources == SOURCES
    other = build(loader.put_model(scene(2)), 'second')
    for code, source in enumerate(SOURCES):
        assert capped.encode(source) == code
        assert capped.decode(np.int32(code)) == source
        assert other.decode(code) == replace(source, stage='second')
        with pytest.raises(ValueError):
            other.encode(source)


def test_convex_model_all_implicit_pairs():
    model = loader.put_model(testing.model('convex'))
    layout = make_contact_layout(model)
    table = build(model, 'collision')
    assert layout.ncand == layout.ncon_max == 40
    assert np.all(layout.pair_id == -1)
    geom = np.repeat(layout.pair_geom, 4, axis=0)
    result = table.bind(5, np.arange(40)[None], geom[None])
    for code in range(40):
        pair, local = divmod(code, 4)
        family = 'plane_convex' if pair < 4 else 'convex_convex'
        source = Source('collision', family, pair, tuple(geom[code]), local)
        assert table.encode(source) == code
        assert result.resolve('collision', 5, 0, code).source == source


def test_duplicate_explicit_pair_in_type_order():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="ball" size=".1"/><geom name="floor" type="plane" size="1 1 .1"/>
      </worldbody><contact><pair geom1="ball" geom2="floor"/><pair geom1="floor" geom2="ball"/>
      </contact></mujoco>''')
    table = build(loader.put_model(mjm), 'collision')
    result = table.bind(0, [[0, 1]], [[[0, 1], [1, 0]]])
    for pair in (0, 1):
        source = Source('collision', 'plane_sphere', pair, (1, 0), 0)
        assert table.encode(source) == pair
        assert result.resolve('collision', 0, 0, pair).source == source


@pytest.mark.parametrize('change', [dict(family='plane_sphere'), dict(pair=0), dict(geom=(1, 3)),
                                    dict(geom=(2, 1)), dict(local=2), dict(local=-1), dict(local=True)])
def test_bad_source(capped, change):
    with pytest.raises(ValueError):
        capped.encode(replace(SOURCES[1], **change))


def test_every_capped_selection(capped):
    rows = [row for row in product(range(-1, 4), repeat=2) if row[0] != row[1] or row[0] == -1]
    geom = geometry(rows)
    geom[:, 1] = geom[:, 1, ::-1].copy()
    result = capped.bind(37, rows, geom)
    for env, row in enumerate(rows):
        for slot, code in enumerate(row):
            contact = result.resolve('first', 37, env, slot)
            if code == -1:
                assert contact is None
            else:
                source = SOURCES[code]
                observed = source.geom[::-1] if slot else source.geom
                assert contact == FinalContact(37, env, slot, code, observed, source)
                result.verify(contact)


def test_uncapped_all_subsets():
    table = build(loader.put_model(scene()), 'first')
    order = (3, 0, 1, 2)
    rows = [[code if mask & (1 << code) else -1 for code in order] for mask in range(16)]
    result = table.bind(0, rows, geometry(rows))
    for mask in range(16):
        for slot, code in enumerate(order):
            contact = result.resolve('first', 0, mask, slot)
            if mask & (1 << code):
                assert contact.source == SOURCES[code]
            else:
                assert contact is None


def test_real_contact_exchange():
    mjm = scene()
    model = loader.put_model(mjm)
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    assert data.ncon == 3
    fields = loader.put_data(mjm, [data], model, dtype=np.float32)
    result = build(model, 'first').bind(0, fields.contact_cand, fields.contact_geom)
    assert [None if item is None else item.source for item in result.rows[0]] == [
        SOURCES[3], SOURCES[0], SOURCES[1], None]


@pytest.mark.parametrize(('row', 'error'), [([0, -1, -1, -1], 'dimension'), ([-1, -1, 2, 1], 'uncapped')])
def test_wrong_destination(row, error):
    with pytest.raises(ValueError, match=error):
        build(loader.put_model(scene()), 'first').bind(0, [row], geometry([row]))


def test_reused_buffers_and_tail(capped):
    cand = np.tile(np.array([1, 2], np.int32), (129, 1))
    geom = geometry(cand)
    old = capped.bind(8, cand, geom)
    cand[-1] = [3, -1]
    geom[-1, 0] = (0, 3)
    new = capped.bind(9, cand, geom)
    assert old.resolve('first', 8, 128, 0).geom == (1, 2)
    assert new.resolve('first', 9, 128, 0).source == SOURCES[3]
    assert new.resolve('first', 9, 128, 1) is None
    assert new.resolve('first', 9, 127, 1).source == SOURCES[2]
    with pytest.raises(ValueError, match='stale'):
        old.resolve('first', 9, 128, 0)
    with pytest.raises(ValueError, match='stale'):
        new.verify(old.resolve('first', 8, 0, 0))
    with pytest.raises(ValueError, match='stale'):
        new.resolve('second', 9, 0, 0)


def test_same_pair_wrong_local_or_final_slot(capped):
    result = capped.bind(0, [[2, 1]], geometry([[2, 1]]))
    record = FinalContact(0, 0, 0, 2, (1, 2), SOURCES[2])
    result.verify(record)
    for wrong in (replace(record, slot=1), replace(record, source=SOURCES[1]), replace(record, cand=1)):
        with pytest.raises(ValueError, match='mismatch'):
            result.verify(wrong)


def test_invalidated_candidate(capped):
    valid = np.array([[True, False, True, True]])
    geom = geometry([[1, 2]])
    with pytest.raises(ValueError, match='inactive'):
        capped.bind(0, [[1, 2]], geom, candidate_valid=valid)
    assert capped.bind(0, [[-1, 2]], geom, candidate_valid=valid).rows[0][0] is None


@pytest.mark.parametrize(('cand', 'error'), [([[1, 1]], 'duplicate'), ([[0, 2]], 'geometry'),
                                           ([[-2, 2]], 'cand'), ([[1., 2.]], 'contact_cand'),
                                           ([[1]], 'contact_cand'), ([1, 2], 'contact_cand')])
def test_bad_final_fields(capped, cand, error):
    with pytest.raises(ValueError, match=error):
        capped.bind(0, cand, geometry([[1, 2]]))


def test_out_of_bounds(capped):
    with pytest.raises(IndexError):
        capped.bind(0, [[4, 0]], geometry([[1, 0]]))
    result = capped.bind(0, [[1, 0]], geometry([[1, 0]]))
    for env, slot in [(-1, 0), (0, -1), (1, 0), (0, 2)]:
        with pytest.raises((ValueError, IndexError)):
            result.resolve('first', 0, env, slot)


def test_unequal_heightfield_windows():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <asset><hfield name="grid" nrow="101" ncol="201" size="10 5 1 .1"/></asset>
      <worldbody><geom type="hfield" hfield="grid"/>
        <body><freejoint/><geom size=".04"/><geom size=".12"/></body>
      </worldbody></mujoco>''')
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    table = build(model, 'hill')
    assert len(table.sources) == layout.ncand == 8 + 32
    for pair, start, width in [(0, 0, 8), (1, 8, 32)]:
        assert layout.candidates[0, pair + 1, 3] == ((pair, start, width),)
        for local in range(width):
            source = Source('hill', 'hfield_sphere', pair, (0, pair + 1), local)
            assert table.encode(source) == start + local
            assert table.decode(start + local) == source


@pytest.mark.parametrize('empty_model', [True, False])
def test_zero_capacity(empty_model):
    mjm = mujoco.MjModel.from_xml_string('<mujoco/>') if empty_model else scene(0)
    table = build(loader.put_model(mjm), 'first')
    assert len(table.sources) == (0 if empty_model else 4)
    for size in (0, 7):
        result = table.bind(0, np.empty((size, 0), np.int32), np.empty((size, 0, 2), np.int32))
        assert result.rows == ((),) * size
