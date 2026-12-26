from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core import solver_workspace_shapes as shapes


def _model(cone='elliptic', solver='Newton', dim=3):
    plane = '<geom type="plane" size="1 1 .1" condim="1"/>' if dim else ''
    xml = f'''<mujoco>
      <option cone="{cone}" solver="{solver}" ls_iterations="3"/>
      <worldbody>{plane}
        <body><freejoint/><geom size=".1" condim="{dim or 1}"/></body>
      </worldbody>
    </mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('solver', ['CG', 'Newton'])
@pytest.mark.parametrize('cone,dim,rows,cones', [
    ('elliptic', 0, 0, 0), ('elliptic', 1, 1, 0), ('elliptic', 3, 3, 1),
    ('elliptic', 6, 6, 1), ('pyramidal', 4, 6, 0), ('pyramidal', 6, 10, 0),
])
def test_resident_interfaces(solver, cone, dim, rows, cones):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch

    model = _model(cone, solver, dim)
    update, search = shapes.constraint_update(model), shapes.linesearch(model)
    update.check_build(_solver.build(model, G=2, update_only=True))
    search.check_build(_solver_linesearch.build(model, G=2))
    for workspace in (update, search):
        fields = workspace.fields
        assert set(fields) == set(workspace.reads + workspace.writes)
        assert fields['efc_J'] == shapes.FieldShape(('row', 'dof'), (rows, 6))
        assert fields['Jaref'] == shapes.FieldShape(('row',), (rows,))
        assert fields['Ma'] == shapes.FieldShape(('dof',), (6,))
        assert fields['fri'].shape == fields['u'].shape == (cones, 6)
        assert fields['dm'].shape == (cones,)
        assert fields['cost'].shape == fields['gauss'].shape == ()
        context = _conv.Context(2)
        inputs = {name: context.temp(*fields[name].tile_tail) for name in workspace.reads}
        if workspace is update:
            outputs = _solver.emit_update_constraint(
                context, model, inputs, inputs['Jaref'], inputs['Ma'], inputs['fri'])
        else:
            outputs = _solver_linesearch.emit_linesearch(context, model, inputs)
        assert {name: tile.shape for name, tile in outputs.items()} == {
            name: fields[name].tile_tail for name in workspace.writes}
    assert update.fields['h'].shape == ((1, 6, 6) if cones and solver == 'Newton' else ())
    assert search.fields['M'].shape == (model.nC,)
    assert search.fields['alpha'].shape == search.fields['improvement'].shape == ()
    for name in update.fields.keys() & search.fields.keys():
        assert update.fields[name] == search.fields[name]


@pytest.mark.simulator
def test_coupled_joints_distinguish_mass_storage_from_dofs():
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch

    xml = '''<mujoco><worldbody>
      <body><joint frictionloss=".1"/><geom size=".1"/>
        <body pos="0 0 .3"><joint/><geom size=".1"/></body>
      </body>
    </worldbody></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)
    update, search = shapes.constraint_update(model), shapes.linesearch(model)
    update.check_build(_solver.build(model, update_only=True))
    search.check_build(_solver_linesearch.build(model))
    assert search.fields['efc_J'].shape == (1, 2)
    assert search.fields['M'].shape == (3,)
    assert update.fields['qfrc_constraint'].shape == (2,)
    with pytest.raises(ValueError, match='Ma'):
        search.check_fields(dict(search.fields, Ma=shapes.linesearch(_model()).fields['Ma']))


@pytest.mark.simulator
@pytest.mark.parametrize('order', [1, 4, 6])
@pytest.mark.parametrize('nrhs', [1, 3])
def test_factor_build(order, nrhs):
    from neuron_sim.primitives.chol import kernel as _chol

    model = _model()
    workspace = shapes.cholesky(model, order=order, nrhs=nrhs)
    workspace.check_build(_chol.build(model, G=3, nv=order, nrhs=nrhs))
    fields = workspace.fields
    assert fields['matrix'] == fields['lower'] == shapes.FieldShape(('order', 'order'), (order, order))
    assert fields['rhs'] == fields['solution'] == shapes.FieldShape(('order', 'rhs'), (order, nrhs))
    assert fields['failed'] == shapes.FieldShape((), ())


@pytest.mark.simulator
def test_empty_and_default_order():
    from neuron_sim.primitives.chol import kernel as _chol

    model = _model()
    empty = shapes.cholesky(model, order=0, nrhs=2)
    assert empty.fields['lower'].shape == (0, 0)
    assert empty.fields['solution'].shape == (0, 2)
    full = shapes.cholesky(model)
    full.check_build(_chol.build(model))
    with pytest.raises(ValueError, match='matrix'):
        full.check_fields(empty.fields)


@pytest.mark.parametrize('order,nrhs', [(-1, 1), (7, 1), (True, 1), (2.5, 1), (1, 0), (2, False)])
def test_invalid_factor_dimensions(order, nrhs):
    with pytest.raises(ValueError, match='order|nrhs'):
        shapes.cholesky(_model(), order=order, nrhs=nrhs)


@pytest.mark.parametrize('dim', [3, 6])
def test_swapped_axes_even_if_square(dim):
    workspace = shapes.constraint_update(_model(dim=dim))
    fields = dict(workspace.fields)
    workspace.check_fields(fields)
    fields['Jaref'], fields['Ma'] = fields['Ma'], fields['Jaref']
    with pytest.raises(ValueError, match='Jaref'):
        workspace.check_fields(fields)
    fields = dict(workspace.fields, efc_J=shapes.FieldShape(('dof', 'row'), (6, dim)))
    with pytest.raises(ValueError, match='efc_J'):
        workspace.check_fields(fields)


@pytest.mark.parametrize('name', ['alpha', 'improvement', 'cost', 'gauss'])
def test_expanded_scalar(name):
    workspace = shapes.linesearch(_model())
    fields = dict(workspace.fields)
    fields[name] = shapes.FieldShape(('dof',), (1,))
    with pytest.raises(ValueError, match=name):
        workspace.check_fields(fields)


@pytest.mark.simulator
def test_stale_model_and_incomplete_interface():
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as _solver_linesearch

    model, old = _model(), _model(dim=6)
    workspace = shapes.linesearch(model)
    with pytest.raises(ValueError, match='efc_J'):
        workspace.check_build(_solver_linesearch.build(old))
    fields = dict(workspace.fields, Jaref=shapes.linesearch(old).fields['Jaref'])
    with pytest.raises(ValueError, match='Jaref'):
        workspace.check_fields(fields)
    del fields['u']
    with pytest.raises(ValueError, match='differing fields'):
        workspace.check_fields(fields)


@pytest.mark.simulator
def test_wrong_build_mode_and_dma_order():
    from neuron_sim.solver.core.solver_common import kernel as _solver

    model = _model(dim=0)
    workspace = shapes.constraint_update(model)
    with pytest.raises(ValueError, match='binding'):
        workspace.check_build(_solver.build(model))
    kernel = _solver.build(model, update_only=True)
    with pytest.raises(ValueError, match='arguments'):
        workspace.check_build(replace(kernel, input_names=kernel.input_names[::-1]))
    with pytest.raises(ValueError, match='arguments'):
        workspace.check_build(replace(kernel, output_names=kernel.writes))
