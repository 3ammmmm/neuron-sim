"""Cloth restart component. Ticks count committed steps, including the split event."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.io.checkpoint import checkpoint_step_extension as archive
from neuron_sim.cloth.core import step_cloth
from neuron_sim.runtime import step_extension
from neuron_sim.sim import Sim
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from tests.support.cases import cloth_cycle_reference as strip

SOURCE = f'''<mujoco><option timestep="{strip.DT}" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'''
TOPOLOGY = ('env_id', 'count', 'node_id', 'face_id', 'faces', 'boundary', 'hinge_id', 'hinges', 'active')
SEAMS = ('seam_id', 'seam_edges', 'seam_active')
FIELDS = STATE_FIELDS + TOPOLOGY + SEAMS + state.MOTION + state.HISTORY
SAVES = (('before', 2), ('after', 3), ('loaded', 4))
END = 6


def schedule():
    """Yield (operation, branch, committed tick); restore itself consumes no step."""
    for tick in range(1, END + 1):
        yield 'step', 'main', tick
        for name, cut in SAVES:
            if tick == cut:
                yield 'save', name, tick
    for name, cut in SAVES:
        yield 'restore', name, cut
        for tick in range(cut + 1, END + 1):
            yield 'step', name, tick


def snapshot(sim):
    """Keep material identities and all integration history, not transient forces."""
    fields = step_extension.read_state(sim)
    return sim.read(*STATE_FIELDS) | {name: fields[name] for name in state.STATE}


def check_frame(actual, continuous, tick, ids):
    """Check restore itself and every subsequent commit against the unbroken run."""
    assert actual.keys() == continuous.keys() == set(FIELDS)
    source = {key: row for row, key in enumerate(continuous['env_id'])}
    assert len(source) == len(continuous['env_id']) and len(set(ids)) == len(ids)
    rows = [source[key] for key in ids]
    np.testing.assert_array_equal(actual['time'], tick * strip.DT, err_msg='time')
    for name in FIELDS:
        value, target = actual[name], continuous[name][rows]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        assert np.isfinite(value).all() and value.tobytes() == target.tobytes(), (tick, name)


def _model():
    flat = strip.FLAT.astype(np.float32)
    binding = cloth.bind(flat, np.zeros_like(flat), strip.FACES, .5, [1, 2, 3, 3, 2, 1], 8,
                         fixed=[True, False, True, False, False, False], seam_sides=strip.SIDES,
                         coordinate=strip.COORD, seam_active=True)
    return state.bind(binding)


def _enable(model, batch, rigid):
    sim = Sim(SOURCE, len(batch.env_id), 'sim')
    sim.write(**rigid)
    step_cloth.enable(sim, model, state.pack(model, batch), lame_lambda=strip.LAM, lame_mu=strip.MU,
                      crease=dict(yield_min=-strip.LIMIT, yield_max=strip.LIMIT, stiffness=strip.SPRING,
                                  damping=1 / 16),
                      seam=dict(stiffness=strip.STITCH, damping=.125, strength=strip.STRENGTH, rate=strip.RATE))
    return sim


@dataclass(frozen=True)
class RestartCase:
    ids: tuple[int, ...]
    control: bool

    def start(self):
        model = _model()
        batch = cloth.create(model.binding, self.ids)
        variation = (batch.env_id % 256).astype(np.float32) / 16384
        batch.position[:, :6, 0] *= 1.125 + variation[:, None]
        batch.position[:, 4, 1] += .125
        batch.position[:, :6, 2] = [.5, 0, 0, -.125, .375, -.5]
        batch.position[:, 5, 2] += variation
        batch.velocity[:, 3, 2] = .25 - variation
        if self.control:
            batch.position[:, 4:6, :2] += [.5, -.875]
        for index, name in enumerate(('previous', 'direction', 'reversal', 'damage'), 1):
            getattr(batch, name)[:] = index / 32 + variation[:, None, None]
        return _enable(model, batch, dict(qvel=.25 + variation[:, None]))

    def save(self, sim, path):
        archive.save_state(sim, path, env_ids=self.ids)

    def template(self, ids):
        """A Sim whose rows are the environments ``ids``, the destination of a restore with ``env_ids=ids``.

        A restore keeps each destination row's own cloth ``env_id`` (checkpoint_step_extension.identity_fields),
        so a restore in another row order needs a template whose rows already carry the target identities.
        """
        model = _model()
        return _enable(model, cloth.create(model.binding, ids), {})

    def restore(self, path):
        sim = self.template(self.ids)
        archive.restore_state(sim, path, env_ids=self.ids)
        return sim

    def advance(self, sim):
        """Return the next Sim: a newly failed stitch releases the middle material edge."""
        sim.step(1)
        fields = step_extension.read_state(sim)
        if not np.any((fields['count'] == 6) & ~fields['seam_active'][:, 0]):
            return sim
        assert not self.control and np.all(fields['count'] == 6) and not fields['seam_active'][:, 0].any()
        model = _model()
        split = cloth.create(model.binding, self.ids, release=[False, True, False],
                             seam_release=~fields['seam_active'])
        for name in ('position', 'velocity'):
            getattr(split, name)[:] = fields[name][:, split.node_id[0, :, 0]]
        for name in state.HISTORY:
            getattr(split, name)[:] = fields[name]
        split.rest_angle[~split.active] = 0
        return _enable(model, split, sim.read('time', 'qpos', 'qvel'))


def restart_cases(seed=0, nenv=7):
    ids = tuple(map(int, np.random.default_rng(seed).permutation(nenv) + 11))
    return RestartCase(ids, False), RestartCase(ids, True)
