"""Continuous frictionless pad crossings, replayed from each public step entry."""

import mujoco
import numpy as np

from tests.support.frame_scoring import CONTACT, STATE
from tests.support.extension_case_runner import require
from tests.support.score_merge import MATCH, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics, mjref

XML = '''<mujoco>
  <option gravity="0 0 0" timestep=".015625" solver="CG" iterations="2" ls_iterations="4">
    <flag island="disable"/>
  </option>
  <default><geom condim="1" solref=".125 1" solimp=".875 .875 .001"/></default>
  <worldbody>
    <geom type="plane" size="2 2 .125"/>
    <site name="zone" pos="-.25 0 0" size=".09375"/>
    <site name="both" size="1"/>
    <body pos="0 0 .125">
      <joint name="travel" type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 0 1"/>
      <geom pos="-.25 0 0" size=".125" mass=".5"/>
      <geom pos=".25 0 0" size=".125" mass=".5"/>
    </body>
  </worldbody>
  <sensor><touch site="both"/><jointpos joint="travel"/><touch site="zone"/></sensor>
</mujoco>'''


def cases(capability, seed):
    require(capability == 'touch', 'expected touch')
    lanes = np.random.default_rng(seed).permutation(7)
    position = np.column_stack((np.full(7, -.125), (lanes - 5.5) / 128)).astype(np.float32)
    velocity = np.full_like(position, [4, -.25])
    lift = np.full_like(position, [0, 256])
    yield dict(capability=capability, name='crossing', source=XML, nenv=len(lanes),
               inputs=dict(qpos=position, qvel=velocity, qfrc_applied=np.zeros_like(position)),
               read_inputs=STATE, frames=[{}, {}, {}, {}, {}, dict(qfrc_applied=lift), {}, {}],
               segments=['sensor_touch'], models={}, outputs=[*CONTACT, 'sensordata', 'ncon', 'time', 'qpos', 'qvel'],
               specialty={MATCH: CONTACT}, score=score, reference=reference)


def replay(entry):
    model = mujoco.MjModel.from_xml_string(XML)
    states = []
    for env in range(len(entry['qpos'])):
        data = mujoco.MjData(model)
        for name in (*STATE, 'qfrc_applied'):
            setattr(data, name, entry[name][env])
        mujoco.mj_step(model, data)
        require(not data.warning.number.any(), 'C step warning')
        states.append(data)
    return model, states


def reference(entry):
    _, states = replay(entry)
    values = {name: np.array([getattr(data, name) for data in states], dtype=entry['qpos'].dtype)
              for name in ('sensordata', 'time', 'qpos', 'qvel')}
    values['ncon'] = np.array([np.count_nonzero(data.contact.efc_address >= 0) for data in states], np.int32)
    rules = {name: dict(kind='exact' if name in ('ncon', 'time') else 'float') for name in values}
    return values, rules


def score(*, level, frame, entry, actual):
    model, states = replay(entry)
    contacts = [mjref.contacts(model, data) for data in states]
    sources = [metrics.replay32_source(model, data.geom_xpos, data.geom_xmat, contact)
               for data, contact in zip(states, contacts, strict=True)]
    with harness_path():
        match = metrics.match_contacts(model, contacts, actual, 'contact_assemble', metrics.Tolerances.load(),
                                       'float32', np.float32, params=True, pointwise=True, replay=sources)
    expected = np.stack([data.sensordata for data in states])
    readings = actual['sensordata']
    require(np.array_equal(readings[:, 1], expected[:, 1]), 'adjacent joint channel')
    require(np.all(readings[expected == 0] == 0), 'stale touch')
    yield SpecialtyResult(level, frame, MATCH, match)
