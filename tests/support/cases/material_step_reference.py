"""Same-input material and velocity references for a sliding sphere over a plane."""

from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.contact.core.contact_assemble.static import BINDING

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
TABLE = metrics.Tolerances.load()
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
ROWS = metrics.seglib.get('constraint_assemble').row_fields
OUTPUT = (*STATE, *BINDING.writes, 'efc_active', 'efc_solref', 'efc_solimp',
          *('efc_' + field for field in ROWS))


@dataclass(frozen=True)
class MaterialFrame:
    before: dict
    output: dict
    pair: tuple
    sides: tuple
    sources: tuple
    vn_before: float
    vn_after: float


def material_case(dtype, cone='elliptic', priorities=(2, 1), swapped=False, condim=3):
    materials = ('friction=".375 .04 .01" solref=".016 .35" solimp=".75 .9 .01 .5 2"',
                 'friction=".875 .02 .01" solref=".020 .45" solimp=".85 .95 .02 .4 3"')
    plane, sphere = materials[::-1] if swapped else materials
    model = loader.compile_source(f'''<mujoco>
      <option timestep=".0078125" gravity="0 0 0" cone="{cone}" jacobian="dense" solver="Newton">
        <flag island="disable"/>
      </option>
      <default><geom condim="{condim}"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="2 2 .1" priority="{priorities[0]}" {plane}/>
        <body><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
          <geom name="ball" size=".125" mass="1" priority="{priorities[1]}" {sphere}/>
        </body>
      </worldbody></mujoco>''')
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    return model, dict(qpos=np.array([[0, .130]], dtype=dtype), qvel=np.array([[.125, -.375]], dtype=dtype))


def material_trace(model, initial, steps=8):
    """Advance once per frame, retaining both sides even outside contact."""
    sim = Sim(model, device='reference', dtype=initial['qpos'].dtype)
    sim.write(**initial)
    raw = loader.put_model(model)
    layout = make_constraint_layout(raw)
    pair = (model.geom('floor').id, model.geom('ball').id)
    sides = tuple((raw.geom_priority[geom], tuple(raw.geom_friction[geom]), tuple(raw.geom_solref[geom]),
                   tuple(raw.geom_solimp[geom])) for geom in pair)
    sources = tuple(geom for geom in pair if raw.geom_priority[geom] == max(side[0] for side in sides))
    for _ in range(steps):
        before = sim.read(*STATE)
        sim.step()
        output = sim.read(*OUTPUT)
        output.update(efc_type=layout.efc_type[None], efc_id=layout.efc_id[None])
        yield MaterialFrame(before, output, pair, sides, sources, before['qvel'][0, 1], output['qvel'][0, 1])


def reference_step(model, before):
    """C retains pre-integration geometry and constraint inputs after Euler."""
    state = mujoco.MjData(model)
    for name in STATE:
        setattr(state, name, before[name][0])
    mujoco.mj_step(model, state)
    assert not state.warning.number.any()
    return state


def check_material_frame(model, frame):
    got = frame.output
    dtype = frame.before['qpos'].dtype
    state = reference_step(model, frame.before)
    contacts = mjref.contacts(model, state)
    replay = metrics.replay32_source(model, state.geom_xpos, state.geom_xmat, contacts)
    match = metrics.match_contacts(model, [contacts], got, 'contact_assemble', TABLE, dtype.name, dtype,
                                   params=True, pointwise=dtype == np.float64, replay=[replay])
    for report in match.results:
        assert report.ok, report.line()
    assert not got['flags'].any() and not got['overflow_count'].any()
    assert got['ncon'][0] == state.ncon == len(match.slot_to_mj[0])
    pair = tuple(model.geom(name).id for name in ('floor', 'ball'))
    assert frame.pair == pair
    for geom, side in zip(pair, frame.sides, strict=True):
        for field, value in zip(('priority', 'friction', 'solref', 'solimp'), side, strict=True):
            np.testing.assert_array_equal(value, getattr(model, 'geom_' + field)[geom], err_msg='material side')
    ranks = model.geom_priority[list(pair)]
    assert frame.sources == tuple(np.asarray(pair)[ranks == ranks.max()]), 'material sources'
    normal = state.geom_xmat[pair[0]].reshape(3, 3)[:, 2]
    point = state.contact[0].pos if state.ncon else state.geom_xpos[pair[1]]
    jacobians = np.empty((2, 3, model.nv))
    for geom, jacobian in zip(pair, jacobians, strict=True):
        mujoco.mj_jac(model, state, jacobian, None, point, model.geom_bodyid[geom])
    projection = normal @ (jacobians[1] - jacobians[0])
    assert frame.vn_before == projection @ frame.before['qvel'][0], 'pre-impact velocity'
    assert frame.vn_after == projection @ got['qvel'][0], 'post-impact velocity'
    rows = mjref.efc(model, state, carried=True)
    checks = metrics.match_rows(model, [rows], [contacts], got, match, 'constraint_assemble', TABLE,
                                dtype.name, dtype, fields=ROWS)
    assert checks and got['efc_active'].sum() == state.nefc
    for report in checks:
        assert report.ok, report.line()
    for slot, record in match.slot_to_mj[0].items():
        assert tuple(contacts['geom'][record]) == pair
        active = got['efc_active'][0] & (got['efc_id'][0] == slot)
        for field in ('solref', 'solimp'):
            assert np.all(got['efc_' + field][0, active] == got['contact_' + field][0, slot])
        if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC or contacts['dim'][record] == 1:
            assert rows['vel'][contacts['efc_address'][record]] == frame.vn_before, 'normal row velocity'
    expected = {name: np.asarray([getattr(state, name)]) for name in STATE}
    testing.assert_fields(got, expected, 'integrate_euler', dtype=dtype)
    return state
