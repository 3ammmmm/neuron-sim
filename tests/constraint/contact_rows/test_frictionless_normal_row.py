"""Replay the normal contact row from pre-projection float32 contact inputs, never from a row.

The reference projection is also compared with MuJoCo's dense constraint rows.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.contact_rows.frictionless_normal_row import frictionless_normal_row
from neuron_sim.types import Binding
from tests.support import fixtures as testing
from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.contact_rows.test_normal_contact_row import contact_inputs

BINDING = Binding('_normal_contact_row', ('jacp1', 'jacp2', 'normal'), ('efc_J',))


@pytest.fixture(scope='module', params=[('base', 1), ('base', 7), ('first', 7), ('second', 7),
                                         ('swap', 7), ('normals', 129)], ids=lambda case: f'{case[0]}-{case[1]}')
def packet(request, tmp_path_factory):
    case, nenv = request.param
    first, second, normal, reference = contact_inputs('both', nenv)
    if case == 'first':
        first[:, 7] += (2, -1, 3)
    elif case == 'second':
        second[:, 0] += (-3, 2, 1)
    elif case == 'swap':
        first, second = second, first
    elif case == 'normals':
        first[:] = first[0]
        second[:] = second[0]
        normal[:] = np.stack([np.roll(normal[0], env % 3) for env in range(nenv)])
    folder = tmp_path_factory.mktemp(f'{case}-{nenv}')
    path = folder / 'inputs.npz'
    np.savez(path, jacp1=first, jacp2=second, normal=normal)
    return path, reference if case == 'base' else None


def replay(path, backend, artifacts):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from neuron_sim.constraint.contact_rows import normal_contact_row as _normal_contact_row
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(BINDING.reads)
        first, second, normal = (archive[name] for name in BINDING.reads)
    nenv, nv, xyz = first.shape
    assert xyz == 3 and second.shape == first.shape and normal.shape == (nenv, 3)
    fields = (first, second, normal[:, None, :])
    assert all(field.dtype == np.float32 for field in fields)
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group).reshape(128, group) % nenv
    ports = [field[lanes] for field in fields]

    def emit(cx, jacp1, jacp2, direction):
        return (_normal_contact_row.emit(cx, jacp1, jacp2, direction),)

    kernel = _efc_jac._wrapper(None, group, [field.shape[1:] for field in fields], emit, BINDING)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if backend == 'nki':
        with _testing.simulator_only():
            tile, = nki.simulate(kernel.function)(*ports)
    elif backend == 'trn2':
        (tile,), seconds, counts = compile_program(kernel, ports, artifacts)
    else:
        raise ValueError(backend)
    assert tile.dtype == np.float32 and tile.shape == (128, group, nv, 1)
    return tile.reshape(-1, nv)[:nenv]


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_frozen_normal_row(packet, backend, tmp_path):
    from tests.support.mujoco_reference import metrics

    path, reference = packet
    actual = replay(path, backend, tmp_path)
    with np.load(path, allow_pickle=False) as archive:
        expected = {'reference': frictionless_normal_row(**archive)}
    if reference is not None:
        expected['MuJoCo'] = reference
    floor, tol = metrics.Tolerances.load().lookup('constraint_contact_frictionless', 'efc_J', 'kernel')
    for _label, row in expected.items():
        result = metrics.check_array('efc_J', actual, row, floor, tol, np.float32)
        assert result.ok, result.line()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scene', ['floor', 'tilted_floor', 'two_bodies'])
def test_contact_row(scene, dtype):
    if scene == 'two_bodies':
        first = '<body pos=".36 -.12 .09"><freejoint/><geom pos="-.03 .04 .02" size=".25"/></body>'
    else:
        axis = '1 2 3' if scene == 'tilted_floor' else '0 0 1'
        first = f'<geom type="plane" size="1 1 .1" zaxis="{axis}"/>'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense"/>
      <default><geom condim="1"/></default><worldbody>{first}
      <body pos="0 0 .1"><freejoint/><geom pos=".08 .02 0" size=".25"/></body>
      </worldbody></mujoco>''')
    jacp1, jacp2, normals, rows = [], [], [], []
    for source in testing.staged(mjm, testing.states(mjm, 7), 'mj_fwdPosition'):
        assert source.ncon == source.nefc == 1
        contact = source.contact[0]
        assert contact.dim == 1 and contact.efc_address == 0
        for body, batch in zip(mjm.geom_bodyid[contact.geom], (jacp1, jacp2), strict=True):
            jacp = np.empty((3, mjm.nv))
            mujoco.mj_jac(mjm, source, jacp, None, contact.pos, body)
            batch.append(jacp.T)
        normals.append(contact.frame[:3].copy())
        rows.append(source.efc_J.reshape(-1, mjm.nv)[contact.efc_address].copy())

    normal = np.asarray(normals, dtype=dtype)
    if scene != 'two_bodies':
        np.testing.assert_array_equal(normal, np.broadcast_to(normal[0], normal.shape))
        normal = normal[0]
    row = frictionless_normal_row(np.asarray(jacp1, dtype=dtype), np.asarray(jacp2, dtype=dtype), normal)
    testing.assert_fields({'efc_J': row}, {'efc_J': rows}, 'constraint_contact_frictionless', dtype=dtype)
