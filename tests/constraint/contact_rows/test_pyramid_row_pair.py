"""Replay selected Jacobian axes without a contact solver or pre-expanded rows.

The row pairs are also compared with MuJoCo's dense constraint rows, in the reference and in the kernel.
"""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.fixtures import assert_fields
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import BINDING
from neuron_sim.constraint.contact_rows.pyramid_row_pair.reference import pyramid_row_pair
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_efc_jac import compile_program


def freeze(path, nenv, variant):
    env = np.arange(nenv, dtype=np.float32)
    normal = np.zeros((nenv, 5), np.float32)
    normal[:, 0] = 1 + env / 32
    normal[:, 2] = -2
    tangents = np.zeros((nenv, 2, 5), np.float32)
    tangents[:, 0, 1] = -3
    tangents[:, 0, 2] = 1
    tangents[:, 1, 3] = 2 + env / 64
    friction = np.stack((.25 + env / 512, .75 - env / 512), axis=1)
    if variant == 'flip-tangent':
        tangents[:, 0] *= -1
    elif variant == 'change-normal':
        normal[:, 0] += 3
        normal[:, 2] *= -1
    np.savez(path, normal=normal, tangents=tangents, friction=friction)

    expected = np.broadcast_to(normal[:, None, None, :], (nenv, 2, 2, 5)).copy()
    for side, sign in enumerate((1, -1)):
        for axis, column in ((0, 1), (0, 2), (1, 3)):
            expected[:, axis, side, column] += sign * friction[:, axis] * tangents[:, axis, column]
    return expected


def replay(backend, path, output):
    with np.load(path, allow_pickle=False) as packet:
        normal, tangents, friction = (packet[name] for name in ('normal', 'tangents', 'friction'))
    if backend == 'reference':
        from neuron_sim.constraint.contact_rows.pyramid_row_pair.reference import pyramid_row_pair

        rows = pyramid_row_pair(normal[:, None], tangents, friction)
    else:
        import nki

        from neuron_sim.constraint.core import efc_jac as _efc_jac
        from neuron_sim.constraint.contact_rows.pyramid_row_pair import kernel as _pyramid_row_pair
        from tests.support import kernel_contract_checks as _testing
        from tests.constraint.core.test_efc_jac import compile_program

        nenv, axes, nv = tangents.shape
        group = (nenv + 127) // 128
        args = []
        for field in (normal, tangents, friction):
            padded = np.full((128 * group, *field.shape[1:]), -13, np.float32)
            padded[:nenv] = field
            args.append(padded.reshape(128, group, -1, 1))

        def emit(cx, normal, tangents, friction):
            return (_pyramid_row_pair.emit(cx, normal, tangents, friction),)

        kernel = _efc_jac._wrapper(None, group, [arg.shape[2:] for arg in args], emit, BINDING)
        if backend == 'nki':
            with _testing.simulator_only():
                tile, = nki.simulate(kernel.function)(*args)
        elif backend == 'trn2':
            (tile,), _, _ = compile_program(kernel, args, output.parent / 'compiled')
        else:
            raise ValueError(backend)
        rows = tile.reshape(128 * group, axes, 2, nv)[:nenv]
    np.save(output, rows, allow_pickle=False)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('variant', ['baseline', 'flip-tangent', 'change-normal'])
def test_pair_replay(tmp_path, nenv, variant):
    packet = tmp_path / 'axes.npz'
    expected = freeze(packet, nenv, variant)
    command = ('import sys; from pathlib import Path; '
               'from tests.constraint.contact_rows.test_pyramid_row_pair import replay; '
               'replay(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))')
    for backend in ('reference', 'nki', 'trn2'):
        output = tmp_path / f'{backend}.npy'
        subprocess.run([sys.executable, '-c', command,
                        backend, packet, output], check=True, cwd=Path(__file__).resolve().parents[3])
        rows = np.load(output, allow_pickle=False)
        assert rows.shape == expected.shape, backend
        for axis in range(expected.shape[1]):
            for side in range(2):
                assert_fields({'efc_J': rows[:, axis, side]}, {'efc_J': expected[:, axis, side]},
                              BINDING.segment, dtype=np.float32)


def contact_batch(dim, nenv, changed_axis):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense" cone="pyramidal"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
      <body pos="0 0 .2"><freejoint/><geom name="ball" size=".25"/></body></worldbody>
      <contact><pair geom1="floor" geom2="ball" condim="{dim}" friction=".53 .81 .32 .24 .17"/></contact>
      </mujoco>''')
    normals, tangents, coefficients, references = [], [], [], []
    for env in range(nenv):
        data = mujoco.MjData(model)
        data.qpos[2] += .0002 * env
        mujoco.mj_fwdPosition(model, data)
        assert data.ncon == 1
        contact = data.contact[0]
        frame = contact.frame.reshape(3, 3)
        angle = .13 * (1 + env)
        cosine, sine = np.cos(angle), np.sin(angle)
        frame[1:] = [[cosine, sine], [-sine, cosine]] @ frame[1:]
        contact.friction[:] *= 1 + .002 * env
        if changed_axis is not None:
            contact.friction[changed_axis] *= .25
        mujoco.mj_makeConstraint(model, data)
        start = contact.efc_address
        assert contact.dim == dim and 0 <= start <= data.nefc - 2 * (dim - 1)
        references.append(data.efc_J.reshape(-1, model.nv)[start:start + 2 * (dim - 1)])
        linear = np.empty((3, model.nv))
        angular = np.empty_like(linear)
        mujoco.mj_jac(model, data, linear, angular, contact.pos, model.geom_bodyid[contact.geom2])
        normals.append(frame[0] @ linear)
        tangents.append(np.concatenate((frame[1:] @ linear, frame[:dim - 3] @ angular)))
        coefficients.append(contact.friction[:dim - 1].copy())
    return *(np.asarray(field, np.float32) for field in (normals, tangents, coefficients)), np.stack(references)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('dim,nenv,axis', [(3, 1, 0), (4, 7, 1), (6, 129, 4)])
def test_row_pairs(dim, nenv, axis, compiled, tmp_path):
    import nki

    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from neuron_sim.constraint.contact_rows.pyramid_row_pair import kernel as _pyramid_row_pair
    from tests.support import kernel_contract_checks as _testing

    group = (nenv + 127) // 128
    baseline = None
    for change in (None, axis):
        normal, tangents, friction, reference = contact_batch(dim, nenv, change)
        assert np.any(normal != 0, axis=1).all()
        assert np.any(tangents[:, 0] != tangents[:, 1], axis=1).all()
        numpy_ref = pyramid_row_pair(normal[:, None, :], tangents, friction).reshape(reference.shape)
        args = []
        for field in (normal, tangents, friction):
            padded = np.full((128 * group, *field.shape[1:]), -13., np.float32)
            padded[:nenv] = field
            args.append(padded.reshape(128, group, -1, 1))

        def emit(cx, normal, tangents, friction):
            return (_pyramid_row_pair.emit(cx, normal, tangents, friction),)

        kernel = _efc_jac._wrapper(None, group, [arg.shape[2:] for arg in args], emit)
        if compiled:
            (tile,), seconds, counts = compile_program(kernel, args, tmp_path / str(change))
        else:
            with _testing.simulator_only():
                tile, = nki.simulate(kernel.function)(*args)
        actual = tile.reshape(-1, *reference.shape[1:])[:nenv]
        for row in range(2 * (dim - 1)):
            got = {'efc_J': actual[:, row]}
            _testing.assert_kernel_fields(BINDING.segment, '*', got, {'efc_J': numpy_ref[:, row]})
            testing.assert_fields(got, {'efc_J': reference[:, row]}, BINDING.segment, dtype=np.float32)
        if change is None:
            baseline = actual.copy()
        else:
            changed = np.any(actual != baseline, axis=-1)
            np.testing.assert_array_equal(changed, np.broadcast_to(np.arange(changed.shape[1]) // 2 == axis,
                                                                   changed.shape))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('direction', range(5))
def test_selected_pair(direction, dtype):
    from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.reference import BINDING

    model = mujoco.MjModel.from_xml_string('''<mujoco><option jacobian="dense" cone="pyramidal"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
      <body pos="0 0 .2"><joint type="free" frictionloss=".1"/><geom name="ball" size=".25"/></body>
      </worldbody><contact><pair geom1="floor" geom2="ball" condim="6" friction=".53 .81 .32 .24 .17"/>
      </contact></mujoco>''')
    layout = make_constraint_layout(loader.put_model(model))
    rows = layout.contact_efc_address[0] + 2 * direction + np.arange(2)
    assert layout.contact_efc_address[0] == model.nv
    np.testing.assert_array_equal(layout.efc_type[rows], ConstraintType.CONTACT_PYRAMIDAL)
    normals, tangents, coefficients, expected = [], [], [], []
    for env in range(3):
        data = mujoco.MjData(model)
        data.qpos[2] += .01 * env
        mujoco.mj_fwdPosition(model, data)
        assert data.ncon == 1
        contact = data.contact[0]
        frame = contact.frame.reshape(3, 3)
        if env == 1:
            frame[1:] = frame[[2, 1]]
            frame[2] *= -1
        contact.friction[:] *= 1 + env / 3
        mujoco.mj_makeConstraint(model, data)
        np.testing.assert_array_equal(rows, contact.efc_address + np.array([2 * direction, 2 * direction + 1]))
        expected.append(data.efc_J.reshape(data.nefc, model.nv)[rows])

        linear = np.empty((3, model.nv))
        angular = np.empty_like(linear)
        mujoco.mj_jac(model, data, linear, angular, contact.pos, model.geom_bodyid[contact.geom2])
        normals.append(frame[0] @ linear)
        tangent = frame[direction + 1] @ linear if direction < 2 else frame[direction - 2] @ angular
        assert np.any(tangent)
        tangents.append(tangent)
        coefficients.append(contact.friction[direction])

    actual = pyramid_row_pair(np.asarray(normals, dtype), np.asarray(tangents, dtype), np.asarray(coefficients, dtype))
    assert actual.shape == (3, 2, model.nv)
    for side in (0, 1):
        testing.assert_fields({'efc_J': actual[:, side]}, {'efc_J': np.asarray(expected)[:, side]},
                              BINDING.segment, dtype=dtype)
