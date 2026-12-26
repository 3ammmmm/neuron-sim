"""Joined-link terms that need an added field of an attached cable, cloth or MPM frame are refused at attach.

Each term reads the field (``cable_node_temperature``, ``cloth_temperature``, ``cloth_applied_force``, the MPM
``temperature``) at its first step; ``Sim.attach`` names the missing field instead.
"""

from types import SimpleNamespace

import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.errors import OptionsError
from neuron_sim.sim import Sim
from tests.cable.core import test_cable_step_entry as cases
from tests.cloth.wiring import case
from tests.coupling.wiring.test_cable_pbd_heat import cable_options, cable_sim
from tests.coupling.wiring.test_cloth_cable_coupling import USE as COUPLING
from tests.coupling.wiring.test_cloth_cable_heat import CONSTANTS as HEAT
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, cloth_options
from tests.coupling.wiring.test_fem_pbd_binding import NENV as MPM_NENV
from tests.coupling.wiring.test_mpm_fem_heat_exchange import fem_options
from tests.coupling.wiring.test_mpm_fem_surface_heat import CONSTANTS as SURFACE
from tests.coupling.wiring.test_mpm_sph_heat import CONSTANTS as MPM_SPH
from tests.coupling.wiring.test_mpm_sph_heat import XML as MPM_XML
from tests.mpm.wiring.test_advance import _values
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state


def plain_cloth():
    """The cloth panel without terms: no cloth_temperature, no cloth_applied_force."""
    model, snapshot = case.panel(NENV)
    return ns.cloth.Options(model, snapshot, dt=cases.DT, uv=case.PANEL_UV)


def plain_cable():
    """The first frame of the cable step entry cases without terms: no cable_node_temperature."""
    target, controls = cases.inputs(NENV, 0, None)
    return ns.cable.Options(target, cases.MATERIALS, controls)


def cloth_cable(*terms):
    return ns.coupling.Options(ns.coupling.Link('cloth', 'cable'), terms=terms)


@pytest.mark.simulator
def test_cloth_cable_heat_refused_without_cloth_temperature():
    with pytest.raises(OptionsError, match='cloth_temperature'):
        cable_sim(plain_cloth(), cable_options(), cloth_cable(ops.Use('cloth_cable_heat', **HEAT)))


@pytest.mark.simulator
def test_cloth_cable_heat_refused_without_cable_temperature():
    with pytest.raises(OptionsError, match='cable_node_temperature'):
        cable_sim(cloth_options(dt=cases.DT), plain_cable(), cloth_cable(ops.Use('cloth_cable_heat', **HEAT)))


@pytest.mark.simulator
def test_cloth_cable_coupling_refused_without_cloth_load():
    """The cloth panel keeps its temperature but takes no added node forces (no load term)."""
    with pytest.raises(OptionsError, match='cloth_applied_force'):
        cable_sim(cloth_options(dt=cases.DT), cable_options(), cloth_cable(COUPLING))


def plain_mpm():
    """The MPM step-entry frame without terms: no particle temperature."""
    return ns.mpm.Options(state=_values(MPM_NENV))


def test_mpm_fem_surface_heat_refused_without_mpm_temperature():
    """The FEM declares its own ``temperature``; it is not taken for the MPM one."""
    sim = Sim(MPM_XML, MPM_NENV, 'reference')
    with pytest.raises(OptionsError, match='MPM particle temperatures'):
        sim.attach(plain_mpm(), fem_options(),
                   ns.coupling.Options(ns.coupling.Link('mpm', 'fem'),
                                       terms=(ops.Use('mpm_fem_surface_heat', **SURFACE),)))
    assert not sim._solvers


def test_mpm_sph_heat_refused_without_mpm_temperature():
    sim = Sim(MPM_XML, MPM_NENV, 'reference')
    with pytest.raises(OptionsError, match='MPM particle temperatures'):
        sim.attach(plain_mpm(), ns.sph.Options(CONFIG, state(nenv=MPM_NENV)),
                   ns.coupling.Options(ns.coupling.Link('mpm', 'sph'), terms=(ops.Use('mpm_sph_heat', **MPM_SPH),)))


def test_declared_with_stage_ignores_another_topics_field():
    from neuron_sim.coupling.wiring import _joined
    from neuron_sim.runtime.layout import FieldSpec
    from neuron_sim.runtime.plan import EXTENSION_KEY, StepExtension
    from neuron_sim.types import Binding

    fem = StepExtension(Binding('fem_like', (), ('temperature',)), 'advance',
                        (FieldSpec('temperature', (4,), 'real', 'advance', 'temperature'),))
    sim = SimpleNamespace(_model=SimpleNamespace(stat={EXTENSION_KEY: (fem,)}), _qualified={})
    assert _joined.declared(sim, 'mpm', 'temperature')
    assert not _joined.declared(sim, 'mpm', 'temperature', stage='mpm')
    mpm = StepExtension(Binding('mpm_like', (), ('mpm_temperature',)), 'advance',
                        (FieldSpec('mpm_temperature', (3,), 'real', 'mpm', 'mpm_temperature'),))
    sim = SimpleNamespace(_model=SimpleNamespace(stat={EXTENSION_KEY: (fem, mpm)}),
                          _qualified={'mpm': {'temperature': 'mpm_temperature'}})
    assert _joined.declared(sim, 'mpm', 'temperature', stage='mpm')
    assert _joined.declared(sim, 'fem', 'temperature')
