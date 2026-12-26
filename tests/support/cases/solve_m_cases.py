"""Host-only solve_m replay packets."""

from pathlib import Path

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from tests.support import fixtures as testing

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments

FREE_XML = ('<mujoco><worldbody><body><freejoint/><geom type="box" pos=".12 -.15 .21" '
            'size=".1 .2 .3"/></body></worldbody></mujoco>')
CASES = {'free-fall': ('free-fall', 314, 0, 16), 'single': ('pendula', 0, 0, 1),
         'boundary': ('pendula', 374, 0, 129)}
PORTS = ('M', 'qLD', 'qLDiagInv', 'qfrc_smooth')
STRUCTURE = ('M_rowadr', 'M_rownnz', 'M_colind', 'dof_parentid')


def generate(name, seed, group, nenv):
    """Build environment-major arrays. Device ports are f32; C record stays f64."""
    first = group * 1000
    if name == 'free-fall':
        xml = FREE_XML
        mjm = mujoco.MjModel.from_xml_string(xml)
        sources = testing.states(mjm, first + nenv, seed)[first:]
        for state in sources:
            mujoco.mj_integratePos(mjm, state.qpos, state.qvel, 1.)
            state.qvel.fill(0)
            state.qfrc_applied.fill(0)
            state.xfrc_applied.fill(0)
            mujoco.mj_forward(mjm, state)
    else:
        path = mjref.model_files(name)[0]
        xml = Path(path).read_text()
        original = runner.build_case(segments.get('solve_m'), name, path, seed=seed, group=group, nenv=nenv)
        mjm, sources = original.mjm_e, original.inputs

    dense = np.empty((nenv, mjm.nv, mjm.nv), dtype='<f8')
    rhs = np.stack([state.qfrc_smooth for state in sources])
    solution = np.empty_like(rhs)
    for index, state in enumerate(sources):
        mujoco.mj_fullM(mjm, state, dense[index])
        mujoco.mj_factorM(mjm, state)
        mujoco.mj_solveM(mjm, state, solution[index:index + 1], rhs[index:index + 1])
    data = loader.put_data(mjm, sources, loader.put_model(mjm), np.float32)
    return dict(version=np.array(1, '<i4'), model=np.array(name), xml=np.array(xml),
                seed=np.array(seed, '<i8'), group=np.array(group, '<i4'),
                env=np.arange(first, first + nenv, dtype='<i4'), dense_M=dense, b=rhs, c_solution=solution,
                **{field: np.array(getattr(mjm, field), dtype='<i4') for field in STRUCTURE},
                **{field: np.ascontiguousarray(getattr(data, field), dtype='<f4') for field in PORTS})


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        packet = dict(archive)
    if packet['version'].item() != 1:
        raise ValueError('unknown solve_m replay version')
    return packet


def rebuild(packet):
    mjm = mujoco.MjModel.from_xml_string(packet['xml'].item())
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.make_data(model, len(packet['env']), np.float32)
    return model, data.replace(**{field: packet[field] for field in PORTS})


def score(packet, solution, *, source):
    """Compare an unpadded [env,dof] array, never infer its execution source."""
    dtype = {'mujoco-c': 'float64', 'nki-sim': 'float32', 'compiled-sim': 'float32', 'chip': 'float32'}[source]
    mjm = mujoco.MjModel.from_xml_string(packet['xml'].item())
    rows = np.repeat(np.arange(mjm.nv), mjm.M_rownnz)
    inputs, snapshots = [], []
    for matrix, force, expected in zip(packet['dense_M'], packet['b'], packet['c_solution'], strict=True):
        state = mujoco.MjData(mjm)
        state.M[:] = matrix[rows, mjm.M_colind]
        state.qfrc_smooth[:] = force
        inputs.append(state)
        snapshots.append(dict(M=matrix, b=force, dense={'qacc_smooth': expected}))
    name = packet['model'].item()
    case = runner.Case(segments.get('solve_m'), 'solve_m', name,
                       name, None, len(inputs), packet['seed'].item(), packet['group'].item(), 1,
                       mjm, mjm, inputs, snapshots, {})
    return runner.compare(case, {'qacc_smooth': solution}, metrics.Tolerances.load(), dtype, dtype)
