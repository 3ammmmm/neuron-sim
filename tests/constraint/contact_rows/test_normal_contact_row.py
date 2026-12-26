"""Project the two point Jacobians from the same active MuJoCo contact."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.frictionless_normal_row import frictionless_normal_row
from neuron_sim.types import Binding
from tests.constraint.core.test_efc_jac import compile_program


def contact_inputs(scene, nenv):
    first = ('<geom type="plane" size="1 1 .1" zaxis="1 2 3"/>' if scene == 'second' else
             '<body pos=".36 -.12 .09"><freejoint/><geom pos="-.03 .04 .02" size=".25"/></body>')
    joint = '' if scene == 'first' else '<freejoint/>'
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense"/>
      <default><geom condim="1"/></default><worldbody>{first}
      <body pos="0 0 .1">{joint}<geom pos=".08 .02 0" size=".25"/></body>
      </worldbody></mujoco>''')
    first_side, second_side, normals, rows = [], [], [], []
    for state in testing.staged(model, testing.states(model, nenv), 'mj_fwdPosition'):
        assert state.ncon == state.nefc == 1
        contact = state.contact[0]
        assert contact.dim == 1 and contact.efc_address == 0
        for batch, body in zip((first_side, second_side), model.geom_bodyid[contact.geom], strict=True):
            jacp = np.empty((3, model.nv))
            mujoco.mj_jac(model, state, jacp, None, contact.pos, body)
            batch.append(jacp.T)
        normals.append(contact.frame[:3].copy())
        rows.append(state.efc_J.reshape(-1, model.nv)[contact.efc_address].copy())
    first_side, second_side, normal = (np.asarray(batch, np.float32) for batch in (first_side, second_side, normals))
    for side, moving in ((first_side, scene != 'second'), (second_side, scene != 'first')):
        projection = np.einsum('evc,ec->ev', side, normal)
        assert np.all(np.any(projection != 0, axis=1) == moving)
    return first_side, second_side, normal, np.stack(rows)


@pytest.mark.parametrize('scene,nenv', [('first', 1), ('second', 7), ('both', 129)])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_normal_row(scene, nenv, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from neuron_sim.constraint.contact_rows import normal_contact_row as _normal_contact_row
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference import metrics

    first, second, normal, reference = contact_inputs(scene, nenv)
    numpy_ref = frictionless_normal_row(first, second, normal)
    nv = first.shape[1]
    group = (nenv + 127) // 128
    fields = (first, second, normal[:, None, :])
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
    binding = Binding('_normal_contact_row', ('jacp1', 'jacp2', 'normal'), ('efc_J',))

    def emit(cx, jacp1, jacp2, direction):
        return (_normal_contact_row.emit(cx, jacp1, jacp2, direction),)

    kernel = _efc_jac._wrapper(None, group, [field.shape[1:] for field in fields], emit, binding)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if compiled:
        (tile,), seconds, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            tile, = nki.simulate(kernel.function)(*args)
    assert tile.shape == (128, group, nv, 1)
    actual = tile.reshape(-1, nv)[:nenv]
    floor, tol = metrics.Tolerances.load().lookup('constraint_contact_frictionless', 'efc_J', 'kernel')
    for _label, expected in [('MuJoCo', reference), ('reference', numpy_ref)]:
        result = metrics.check_array('efc_J', actual, expected, floor, tol, np.float32)
        assert result.ok, result.line()
