"""Moving-window height-field/convex kernel on Trainium, against the window reference and MuJoCo C.

Fields larger than four prisms give each height-field/box and height-field/mesh pair a window of prisms that
follows the solid. On the chip, with one and two environments per partition and a partial last batch, these
tests check every written field against the window reference, the 50-contact pair limit on a flat box pressed
into a fine flat field, that padded lanes do not change valid ones, and the contacts against MuJoCo C. Every
launch must run this kernel on the chip.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.narrowphase_hfield_convex import reference as numpy_ref
from neuron_sim.runtime import loader
from tests.contact.hfield import test_hfield_convex_window as window
from tests.contact.hfield import test_hfield_convex_window_kernel as simulated
from tests.contact.hfield import test_narrowphase_hfield_convex as whole
from tests.support import fixtures as testing

pytestmark = pytest.mark.chip

SEGMENT = whole.SEGMENT
KINDS = window.KINDS
# (nenv, environments per partition): full batches, and 129 environments for a partial last batch.
CASES = [(128, 1), (256, 2), (129, 1), (129, 2)]


@contextmanager
def _chip_launches():
    """Record the kernel launches made inside the block; on exit, each one must have run this kernel on the chip.

    Both launch paths of kernel_contract_checks._outputs end in device._launch: the segment run for one
    environment per partition, and the packed batch for more. The record is the launch log that call fills.
    """
    from neuron_sim.runtime import device as _device

    launches = []
    launch = _device._launch

    def record(model, data, kernel, log, transfers=None):
        start = len(log)
        launch(model, data, kernel, log, transfers)
        launches.extend(log[start:])

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(_device, '_launch', record)
        yield launches
    assert launches, 'no kernel launch reached the chip'
    for item in launches:
        assert item['executed'] == 'chip' and item['kernel'] == SEGMENT, item


def _outputs(model, data, group):
    """Fields written by the window kernel on the chip, keyed by name, one row per environment."""
    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel
    from tests.support import kernel_contract_checks as _testing

    with _chip_launches() as launches:
        got = _testing._outputs(model, data, kernel.build(model, group), device='trn')
    # Each launch records the environments it ran. One per partition runs exactly nenv; G per partition runs
    # the batch padded to whole launches of 128 * G environments.
    block = 128 * group
    covered = data.nenv if group == 1 else -(-data.nenv // block) * block
    assert sum(item['nenv'] for item in launches) == covered, launches
    return got


def _counts(got, nenv):
    counts = np.asarray(got['ncon']).ravel()
    assert counts.shape == (nenv,)
    return counts


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize(('nenv', 'group'), CASES)
def test_fields(kind, nenv, group):
    """Every written field matches the window reference, on scenes with touching, lifted and outside solids."""
    _, model, data, _ = window.window_inputs(kind, nenv)
    simulated._window_table(model)
    expected = numpy_ref.run(model, data)
    counts = np.asarray(expected.ncon).ravel()
    assert (counts > 0).any() and (counts == 0).any()
    got = _outputs(model, data, group)
    whole._compare(SimpleNamespace(**got), expected)
    np.testing.assert_array_equal(_counts(got, nenv), counts)


@pytest.mark.parametrize(('nenv', 'group'), CASES)
def test_limit(nenv, group):
    """A flat box pressed into a fine flat field touches more than 50 prisms: the kernel keeps 50 per env.

    The contact counts, flags and overflow counters equal the reference. Equal float32 depths may be kept in
    either order, so the kept prisms must be a set MuJoCo's deepest-then-farthest selection can choose, and
    each kept record must match its prism.
    """
    _, model, data, _ = window.limit_inputs(nenv)
    (_, width), = simulated._window_table(model)[1]
    assert width > mujoco.mjMAXCONPAIR
    expected = numpy_ref.run(model, data)
    got = _outputs(model, data, group)
    counts = _counts(got, nenv)
    assert (counts <= mujoco.mjMAXCONPAIR).all()
    assert counts.max() == mujoco.mjMAXCONPAIR
    np.testing.assert_array_equal(counts, np.asarray(expected.ncon).ravel())
    assert simulated._check_limited(model, data, got) > 0


@pytest.mark.parametrize('scene', [*KINDS, 'limit'])
def test_padding(scene, monkeypatch):
    """With 1, 7 and 129 environments, zeroing the inputs of the lanes past nenv leaves valid lanes byte-equal."""
    from tests.support import kernel_contract_checks as _testing

    def inputs(_segment, _model, nenv, _seed):
        built = window.limit_inputs(nenv) if scene == 'limit' else window.window_inputs(scene, nenv)
        return built[1], built[2]

    monkeypatch.setattr(_testing, 'fixture', inputs)
    with _chip_launches():
        _testing.check_padding(SEGMENT, '*', device='trn')


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('group', [1, 2])
def test_mujoco_contacts(kind, group):
    """The chip's contacts match MuJoCo C's collision of the same poses at the kernel tolerance."""
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm, model, data, poses = window.window_inputs(kind, 12, seed=1)
    actual = data.replace(**_outputs(model, data, group))
    whole._compare(actual, numpy_ref.run(model, data))
    assert actual.ncon.any() and not actual.ncon.all()
    references = [mjref.contacts(mjm, state) for state in testing.staged(mjm, poses, 'mj_collision')]
    result = metrics.match_contacts(mjm, references, loader.get_data(model, actual), SEGMENT,
                                    metrics.Tolerances.load(), 'kernel', np.float32, family='hfield_convex')
    errors = [item.line() for item in result.results if not item.ok]
    assert not errors, errors
