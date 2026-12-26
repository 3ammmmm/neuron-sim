import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


@pytest.fixture(params=[np.float64, np.float32], scope='module')
def batch(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="2 2 .125"/>
        <body><joint type="slide" axis="0 0 1"/><geom name="left" size=".125"/></body>
        <body pos="1 0 0"><joint type="slide" axis="0 0 1"/><geom name="right" size=".125"/></body>
      </worldbody><contact>
        <pair geom1="floor" geom2="left" margin=".02" gap=".015"/>
        <pair geom1="floor" geom2="right" margin=".05" gap=".03"/>
      </contact></mujoco>''')
    mjm.pair_margin[:] = mjm.pair_margin.astype(dtype)
    mjm.pair_gap[:] = mjm.pair_gap.astype(dtype)
    model = loader.put_model(mjm)
    sources = []
    for heights in ((.5, .15), (.135, .19), (.135, .15)):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(heights, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    data = loader.make_data(model, len(sources), dtype).replace(
        geom_xpos=np.stack([source.geom_xpos for source in sources]).astype(dtype),
        geom_xmat=np.stack([source.geom_xmat.reshape(-1, 3, 3) for source in sources]).astype(dtype))
    return mjm, make_contact_layout(model), sources, contact_assemble.run(model, data)


@pytest.mark.parametrize(('env', 'detected', 'active'), [
    (0, ('right',), ('right',)),
    (1, ('left', 'right'), ('left',)),
    (2, ('left', 'right'), ('left', 'right')),
], ids=['leading_hole', 'within_gap', 'both_active'])
def test_pair_margin_by_slot(batch, env, detected, active):
    mjm, layout, sources, result = batch
    assert layout.npair == layout.ncand == layout.ncon_max == 2
    records = {tuple(contact.geom): contact for contact in sources[env].contact}
    assert len(records) == sources[env].ncon == len(detected)
    assert result.ncon[env] == len(active)

    for position, name in enumerate(('left', 'right')):
        geom = (mjm.geom('floor').id, mjm.geom(name).id)
        ((pair, candidate, width),) = layout.candidates[(*geom, 3)]
        assert width == 1 and candidate == position
        slot = slot_of_candidate(layout, 3, position)
        assert slot == position
        np.testing.assert_array_equal(result.contact_geom[env, slot], geom)
        assert (geom in records) == (name in detected)
        assert result.contact_cand[env, slot] == (candidate if name in active else -1)
        if geom not in records:
            continue
        contact = records[geom]
        if name in active:
            assert contact.efc_address >= 0 and contact.dist < contact.includemargin
        else:
            assert contact.efc_address == -1
            assert contact.includemargin < contact.dist < contact.includemargin + mjm.pair_gap[layout.pair_id[pair]]
            assert result.pair_hit[env, pair]
            testing.assert_fields({'cand_dist': result.cand_dist[env, candidate]}, {'cand_dist': contact.dist},
                                  'contact_assemble', dtype=result.dtype)
        testing.assert_fields({'contact_includemargin': result.contact_includemargin[env, slot]},
                              {'contact_includemargin': contact.includemargin}, 'contact_assemble', dtype=result.dtype)
