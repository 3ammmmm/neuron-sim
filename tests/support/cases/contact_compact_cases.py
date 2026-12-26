"""Generate the four environment-major contact packets in one portable .npz."""

import mujoco
import numpy as np

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact.reference import assemble

NAMES = ('underfull', 'exact', 'overflow', 'cutoff_tie')
INPUTS = ('cand_dist', 'cand_pos', 'cand_frame', 'pair_hit', 'flags', 'overflow_count')


def model_xml():
    bodies, pairs = [], []
    for index in range(5):
        bodies.append(f'<body><freejoint/><geom name="cap{index}" type="capsule" size=".1 .2"/></body>')
        pairs.append(f'<pair geom1="floor" geom2="cap{index}" margin=".125" friction="{index+1} .2 .3 .4 .5"/>')
    return ('<mujoco><custom><numeric name="max_contact_points" data="8"/></custom>'
            '<default><geom contype="0" conaffinity="0"/></default><worldbody>'
            f'<geom name="floor" type="plane" size="1 1 1"/>{"".join(bodies)}</worldbody>'
            f'<contact>{"".join(pairs)}</contact></mujoco>')


def load_model(xml):
    return loader.put_model(mujoco.MjModel.from_xml_string(str(xml)))


def save_cases(path):
    xml = model_xml()
    model = load_model(xml)
    layout = make_contact_layout(model)
    params = make_contact_params(model)
    data = loader.make_data(model, len(NAMES), np.float32)
    data.cand_dist[:] = [-6, -1, -8, -4, -9, -3, -7, -2, -10, -5]
    data.pair_hit[:] = True
    data.pair_hit[0, 1:4] = False
    data.cand_dist[1, [2, 8]] = params.includemargin[[2, 8]]
    data.cand_dist[3, 1] = data.cand_dist[3, 5]
    for field in (data.cand_pos, data.cand_frame):
        field[:] = np.arange(1, field.size + 1, dtype=np.float32).reshape(field.shape)
    data.flags[:] = 0x40000003 | (np.array([1, 0, 0, 1]) << flags.bit('CONTACT_OVERFLOW'))
    data.overflow_count[:] = (1 << 25) + np.arange(data.overflow_count.size).reshape(data.overflow_count.shape) + 1

    expected = assemble(layout, params, data.cand_dist, data.cand_pos, data.cand_frame, data.pair_hit)
    dropped = expected['contact_overflow']
    expected['flags'] = data.flags | ((dropped > 0).astype(np.int32) << flags.bit('CONTACT_OVERFLOW'))
    expected['overflow_count'] = data.overflow_count.copy()
    expected['overflow_count'][:, flags.counter_index('contact_overflow')] += dropped
    expected['has_contact'] = (expected['ncon'] > 0).astype(np.int32)
    expected['active'] = expected['contact_cand'] >= 0
    np.savez(path, names=NAMES, xml=xml, capacity=layout.ncon_max,
             **{name: getattr(data, name) for name in INPUTS},
             **{'expected_' + name: value for name, value in expected.items()})


def pack(model, archive, rows):
    data = loader.make_data(model, len(rows), np.float32)
    return data.replace(**{name: archive[name][rows] for name in INPUTS})
