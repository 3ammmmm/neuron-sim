"""Resident collision observations along free, constant-velocity trajectories."""

from dataclasses import replace
from functools import cache
from types import ModuleType

import mujoco
import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import layout
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.nonconvex_mesh.host import load
from neuron_sim.runtime.step_extension import StepExtension
from tests.contact.core.test_nonconvex_mesh import scene
from tests.contact.core.test_nonconvex_mesh import KEY, reference
from tests.support.extension_case_runner import require
from tests.support.segment_chip_measure import harness_path, metrics, mjref

CAPABILITY = 'nonconvex_mesh'
DT = .125
XML = scene(cap=1).replace('<custom>', f'''<option gravity="0 0 0" timestep="{DT}">
    <flag constraint="disable"/></option><custom>''')
SEGMENT = 'groove_narrowphase_sphere_convex_source_compact'


def __getattr__(name):
    if name == 'PORTS':
        from neuron_sim.contact.convex_ccd.nonconvex_contacts import kernel as nonconvex_contacts
        return nonconvex_contacts.BINDING
    if name == 'BINDING':
        PORTS = __getattr__('PORTS')
        return replace(PORTS, segment=SEGMENT, writes=tuple('nc_' + name for name in PORTS.writes))
    raise AttributeError(name)


CONTACT = ('contact_geom', 'contact_dist', 'contact_pos', 'contact_frame', 'contact_includemargin')
OUTPUTS = ('qpos', 'qvel', 'time', 'nc_ncon', 'nc_flags', 'nc_overflow_count', *('nc_' + key for key in CONTACT))


def _build(model, G=1):
    from neuron_sim.contact.convex_ccd.nonconvex_contacts import kernel as nonconvex_contacts
    PORTS = __getattr__('PORTS')
    BINDING = __getattr__('BINDING')
    _, source = load(XML)
    for field in ('geom_pos', 'geom_quat', 'geom_type', 'geom_dataid', 'geom_bodyid'):
        np.testing.assert_array_equal(getattr(model, field), getattr(source, field).astype(model.dtype))
    leaf, = nonconvex_contacts.build(source, G).steps
    # region names are registry units (``ops.unit_of``), which drop leading underscores
    require(leaf.regions == ('broadphase', KEY, 'SourceCompact'), 'missing convex or recovery region')
    require(leaf.output_names == PORTS.writes, 'incompatible assembly outputs')
    return replace(leaf, segment=SEGMENT, writes=BINDING.writes, output_names=BINDING.writes)


def extension(model):
    PORTS = __getattr__('PORTS')
    BINDING = __getattr__('BINDING')
    name = ops.label(SEGMENT, 'kernel')
    module = ModuleType(name)
    module.BINDING = BINDING
    module.build = _build
    ops.provide(SEGMENT, 'kernel', module)
    table = layout.table(model)
    fields = tuple(replace(table[key], name=target, stage='advance', put=target, get=None, zero=0)
                   for key, target in zip(PORTS.writes, BINDING.writes, strict=True))
    return StepExtension(BINDING, 'advance', fields)


@cache
def pieces():
    """The engine model of the scene: the step stores its piece geom ids, ``geom_source`` maps them to MJCF ids."""
    return load(XML)[1]


def trajectories(seed):
    start = np.array([[1.5, 3.5, .5], [.5, 2, 1.1875], [2.5, 2, 1.1875],
                      [1, .5, 1.1875], [.5, 0, 1.1875], [1.125, 2, .5], [1.875, 2, .5]], np.float32)
    velocity = np.array([[0, -4, 0], [4, 0, 0], [-4, 0, 0], [4, 0, 0],
                         [0, 4, 0], [1.5, 0, 0], [-1.5, 0, 0]], np.float32)
    order = np.random.default_rng(seed).permutation(len(start))
    pose = np.zeros((len(start), 7), np.float32)
    pose[:, :3], pose[:, 3] = start[order], 1
    return dict(qpos=pose, qvel=np.pad(velocity[order], ((0, 0), (0, 3))), time=np.zeros(len(start), np.float32))


def snapshots(poses):
    model = reference('groove', '')
    if poses.dtype == np.float32:
        model = mjref.round_model_f32(model)
    state = mujoco.MjData(model)
    refs, replay = [], []
    for pose in poses:
        state.qpos[:] = pose
        mujoco.mj_forward(model, state)
        state.geom_xpos[:] = state.geom_xpos.astype(poses.dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(poses.dtype)
        mujoco.mj_collision(model, state)
        contacts = mjref.contacts(model, state)
        if poses.dtype == np.float32:
            replay.append(metrics.replay32_source(model, state.geom_xpos.copy(), state.geom_xmat.copy(), contacts))
        active = {name: value[contacts['active']] for name, value in contacts.items()}
        if len(active['dist']) > 1:
            require(len(active['dist']) == 2 and len(set(active['geom'][:, 1])) == 2, 'unexpected contact set')
            for values in (active['pos'], active['frame'][:, :3], active['dist']):
                require(np.abs(values[0] - values[1]).sum() < 1e-6, 'distinct witnesses exceed one slot')
        refs.append(active)
    return model, refs, replay


def match(poses, actual):
    model, refs, replay = snapshots(poses)
    got = {key: actual['nc_' + key].copy() for key in CONTACT}
    engine = pieces()
    source = np.asarray(engine.geom_source)
    candidates = actual['nc_contact_cand'][:, 0]
    selected = []
    for env, ref in enumerate(refs):
        children = ref['geom'][:, 1]
        active = bool(len(children))
        require(actual['nc_ncon'][env] == int(active), f'env {env}: contact count')
        if not active:
            require(candidates[env] == -1, f'env {env}: stale candidate')
            selected.append(ref)
            continue
        require(np.array_equal(source[got['contact_geom'][env, 0]], [1, 0]), f'env {env}: source identity')
        legal = children if poses.dtype == np.float32 else [min(children)]
        require(candidates[env] in legal, f'env {env}: wrong child')
        require(np.array_equal(got['contact_geom'][env, 0], [engine.ngeom - 1, candidates[env]]),
                f'env {env}: piece identity')
        choice = children == candidates[env]
        selected.append({name: value[choice] for name, value in ref.items()})
        got['contact_geom'][env, 0] = [model.ngeom - 1, candidates[env]]
    with harness_path():
        result = metrics.match_contacts(model, selected, got, KEY, metrics.Tolerances.load(), poses.dtype.name,
                                        poses.dtype, pointwise=True, replay=replay or None)
    failures = [row.line() for row in result.results if not row.ok]
    require(not failures, str(failures))
    return dict(results=[row.as_json() for row in result.results], replay=result.replay,
                children=candidates.tolist(), source=actual['nc_contact_geom'][:, 0].tolist(),
                c_children=[ref['geom'][:, 1].tolist() for ref in refs], replay_sources=len(replay))


def expected(entry):
    pose = entry['qpos'].copy()
    pose[:, :3] += entry['qvel'][:, :3] * DT
    count = len(pose)
    _, refs, _ = snapshots(entry['qpos'])
    values = dict(qpos=pose, qvel=entry['qvel'], time=entry['time'] + DT,
                  nc_ncon=np.array([bool(len(ref['dist'])) for ref in refs], np.int32),
                  nc_flags=np.zeros(count, np.int32), nc_overflow_count=np.zeros_like(entry['nc_overflow_count']),
                  nc_contact_geom=np.tile(np.array([pieces().ngeom - 1, 0], np.int32), (count, 1, 1)))
    for name, tail in [('dist', ()), ('pos', (3,)), ('frame', (3, 3)), ('includemargin', ())]:
        array = np.full((count, 1, *tail), CONTACT_INACTIVE_DIST if name == 'dist' else 0, np.float32)
        for env, ref in enumerate(refs):
            if len(ref['dist']):
                array[env, 0] = ref[name][0].reshape(tail)
        values['nc_contact_' + name] = array
    rules = {key: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for key, value in values.items()}
    # the step stores piece ids; the seam witness picks the piece, so compare the source geoms
    rules['nc_contact_geom']['table'] = np.asarray(pieces().geom_source)
    return values, rules


def cases(capability, seed):
    require(capability == CAPABILITY, 'expected nonconvex_mesh')
    expanded, model = load(XML)
    inputs = trajectories(seed)
    yield dict(name='groove', capability=capability, source=expanded, nenv=len(inputs['time']), inputs=inputs,
               extensions=(extension(model),), segments=[SEGMENT], models={}, frames=[{} for _ in range(5)],
               outputs=OUTPUTS, reference=expected)
