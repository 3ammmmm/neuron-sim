"""Convex mesh contact kernels on Trainium: plane, box, sphere, capsule and mesh against a convex hull.

Each family runs on the chip against its NumPy reference with one and two environments per partition,
keeps padded lanes out of the valid results, and reproduces MuJoCo C's contact set on one batch of
poses that touch.
"""

import numpy as np
import pytest

from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.runtime import launcher, loader
from tests.contact.convex_ccd import test_narrowphase_capsule_convex as capsules
from tests.contact.convex_ccd import test_narrowphase_sphere_convex as spheres
from tests.support import fixtures as testing
from tests.support.mujoco_reference import metrics, mjref
from tests.support.mujoco_reference.runner import contact_state

pytestmark = pytest.mark.chip

PLANE = 'narrowphase_plane_convex'
CONVEX = 'narrowphase_convex_convex'
CAPSULE = 'narrowphase_capsule_convex'
SPHERE = 'narrowphase_sphere_convex'
GROUPS = [(128, 1), (256, 2)]
ASSETS = [(PLANE, 'convex'), (PLANE, 'boxstack'), (CONVEX, 'convex'), (CAPSULE, 'primitives')]
FAMILIES = {PLANE: 'plane_convex', CONVEX: 'convex_convex', CAPSULE: 'capsule_convex', SPHERE: 'sphere_convex'}

# The capsule above a cube mesh's edge, with a detection margin, as the simulator tests pose it.
MESH_AXIS = '.64 0 .64 2 0 2'
MESH_MARGIN = 1.25
MESH_SHIFTS = (0., -.4, .7)
# Sphere centres around a unit box: faces, edges, corners and the centre each give MuJoCo one contact.
BOX_CENTERS = ([1.1, 0, .1], [1.1, 1.12, .3], [1.12, 1.1, -1.08], [.4, .8, -.3], [0, 0, 0], [1, .2, .3],
               [-4, -1, 6])


def _against_reference(segment, model, data, group):
    """Run one inline scene on the chip and compare every written field with the reference."""
    from tests.support import kernel_contract_checks as _testing

    expected = launcher.run_segment(model, data, segment, device='reference')
    kernel = _testing._module(segment).build(model, group)
    got = _testing._outputs(model, data, kernel, device='trn')
    _testing.assert_kernel_fields(segment, '*', got, {name: getattr(expected, name) for name in kernel.writes})
    return got


def _padding(monkeypatch, segment, inputs):
    """check_padding on an inline scene: inputs(nenv) gives (model, data) for 1, 7 and 129 environments."""
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setattr(_testing, 'fixture', lambda _segment, _model, nenv, _seed: inputs(nenv))
    _testing.check_padding(segment, '*', device='trn')


def _inputs(mjm, sources):
    """Kernel inputs after the reference broadphase, and the MuJoCo C states after collision."""
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    model = loader.put_model(mjm)
    data = broadphase.run(model, loader.put_data(mjm, poses, model, np.float32))
    return model, data, testing.staged(mjm, poses, 'mj_collision')


def _asset_batch(name, family, count=8):
    """Seeded states of a shipped model, each moved until a pair of the family touches."""
    mjm = testing.model(name)
    sources = [contact_state(f'{name}/{name}.xml', mjm, 0, index, family) for index in range(count)]
    return (mjm, *_inputs(mjm, sources))


def _replay(segment, mjm, model, data, refs, tolerances):
    """Match the chip's contacts with MuJoCo C's, as sets, at the kernel tier."""
    from tests.support import kernel_contract_checks as _testing

    family = FAMILIES[segment]
    expected = [mjref.contacts(mjm, ref) for ref in refs]
    assert any(len(contacts['dist']) for contacts in expected), 'no MuJoCo contact to compare'
    got = _testing._outputs(model, data, _testing._module(segment).build(model), device='trn')
    assert np.asarray(got['ncon']).max() > 0
    replay = [metrics.replay32_source(mjm, ref.geom_xpos, ref.geom_xmat, contacts)
              for ref, contacts in zip(refs, expected, strict=True)]
    result = metrics.match_contacts(mjm, expected, loader.get_data(model, data.replace(**got)), segment,
                                    tolerances, 'kernel', np.float32, family=family, replay=replay)
    errors = [item.line() for item in result.results if not item.ok]
    assert not errors, '\n'.join(errors)


def _capsule_mesh(nenv):
    """The capsule over a cube mesh, cycling through a touching, a deeper and a separated height."""
    shifts = np.resize(MESH_SHIFTS, nenv)
    model, data, _ = capsules._scene(MESH_AXIS, MESH_MARGIN, shifts=shifts, mesh=True, dtype=np.float32)
    return model, data


def _tetra_centers():
    """Sphere centres off a face, an edge and a vertex of the shared tetrahedron, as in its simulator test."""
    outward = np.array([1., 1., -1.]) / np.sqrt(3.)
    points = np.array([outward / np.sqrt(3.), [1, 0, 0], [1, 1, 1], outward / np.sqrt(3.)])
    normals = np.array([-outward, [-1, 0, 0], -np.ones(3) / np.sqrt(3.), -outward])
    heights = np.array([.11, .15, 2., -.12])
    return points - heights[:, None] * normals


@pytest.fixture(params=['box', 'mesh'])
def sphere_xml(request, tmp_path):
    path = tmp_path / f'sphere_{request.param}.xml'
    path.write_text(spheres.xml(None if request.param == 'box' else spheres.SKEW))
    return str(path)


@pytest.mark.parametrize('nenv,group', GROUPS)
@pytest.mark.parametrize('segment,name', ASSETS)
def test_asset_fields(segment, name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(segment, name, nenv, group, 42, device='trn')


@pytest.mark.parametrize('segment,name', ASSETS)
def test_asset_padding(segment, name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(segment, name, device='trn')


@pytest.mark.parametrize('nenv,group', GROUPS)
def test_capsule_mesh_fields(nenv, group):
    model, data = _capsule_mesh(nenv)
    got = _against_reference(CAPSULE, model, data, group)
    assert np.asarray(got['ncon']).max() > 0


def test_capsule_mesh_padding(monkeypatch):
    _padding(monkeypatch, CAPSULE, _capsule_mesh)


@pytest.mark.parametrize('nenv,group', GROUPS)
def test_sphere_fields(sphere_xml, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SPHERE, sphere_xml, nenv, group, 113, device='trn')


def test_sphere_padding(sphere_xml):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SPHERE, sphere_xml, device='trn')


@pytest.mark.parametrize('segment,name', ASSETS)
def test_asset_contacts(segment, name):
    mjm, model, data, refs = _asset_batch(name, FAMILIES[segment])
    _replay(segment, mjm, model, data, refs, metrics.Tolerances.load().for_model(name))


def test_capsule_mesh_contacts():
    _, _, sources = capsules._scene(MESH_AXIS, MESH_MARGIN, shifts=MESH_SHIFTS, mesh=True, dtype=np.float32)
    mjm = sources[0].model
    _replay(CAPSULE, mjm, *_inputs(mjm, sources), metrics.Tolerances.load())


@pytest.mark.parametrize('mesh', [False, True], ids=['box', 'mesh'])
def test_sphere_contacts(mesh):
    centers = _tetra_centers() if mesh else np.array(BOX_CENTERS, float)
    _, _, sources = spheres.reference_scene(centers, np.float32, mesh=mesh)
    mjm = sources[0].model
    _replay(SPHERE, mjm, *_inputs(mjm, sources), metrics.Tolerances.load())
