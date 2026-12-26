"""Rebuildable contact-slot inputs and expected destinations, independent of host exchange."""

from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import layout_constraint, layout_contact, loader
from tests.support import fixtures as testing


@dataclass(frozen=True)
class Candidate:
    candidate: int
    geom: tuple
    body: tuple
    slot: int
    rows: tuple
    contact: int | None
    source_rows: tuple


def build_witness():
    """Return (MjModel, Model, forwarded MjData list, per-environment candidate records)."""
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <worldbody><geom type="plane" size="3 3 .1" contype="1" conaffinity="0"/>
        <body pos="-1 0 .125"><joint type="slide" axis="0 0 1"/><geom class="ball"/></body>
        <body pos="0 0 .125"><joint type="slide" axis="0 0 1"/><geom class="ball"/></body>
        <body pos="1 0 .125"><joint type="slide" axis="0 0 1"/><geom class="ball"/></body>
      </worldbody><default><default class="ball"><geom type="sphere" size=".25"
        contype="0" conaffinity="1"/></default></default></mujoco>''')
    model = loader.put_model(mjm)
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for joint, source in enumerate(sources):
        source.qpos[joint] = .5
    sources = testing.staged(mjm, sources, 'mj_forward')

    layout = layout_contact.make_contact_layout(model)
    constraints = layout_constraint.make_constraint_layout(model)
    slots = np.flatnonzero(layout.contact_dim == 3)
    group = sorted((candidate, pair) for entries in layout.candidates.values() for pair, start, width in entries
                   if layout.pair_dim[pair] == 3 for candidate in range(start, start + width))
    kind = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
    records = []
    for source in sources:
        contacts = {tuple(sorted(contact.geom)): index for index, contact in enumerate(source.contact)}
        environment = []
        for slot, (candidate, pair) in zip(slots, group, strict=True):
            geom = layout.pair_geom[pair]
            contact = contacts.get(tuple(sorted(geom)))
            rows = np.flatnonzero((constraints.efc_type == kind) & (constraints.efc_id == slot))
            source_rows = () if contact is None else tuple(np.flatnonzero(
                (source.efc_type == kind) & (source.efc_id == contact)))
            environment.append(Candidate(candidate, tuple(geom), tuple(model.geom_bodyid[geom]), slot,
                                         tuple(rows), contact, source_rows))
        records.append(tuple(environment))
    return mjm, model, sources, tuple(records)
