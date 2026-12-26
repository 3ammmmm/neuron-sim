"""The FEM-cloth link loads on the reference device without the kernel toolchain."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

_BLOCKED = '''
import sys


class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] == 'nki':
            raise ImportError('nki is blocked for this test')
        return None


sys.meta_path.insert(0, Blocked())
for name in list(sys.modules):
    if name.partition('.')[0] == 'nki':
        del sys.modules[name]

from neuron_sim.cloth.core.cloth_step_entry import reference as cloth_reference
from neuron_sim.coupling.deformable import step_fem_cloth
from neuron_sim.coupling.deformable.fem_cloth_advance import reference

assert step_fem_cloth.CLOTH.local == cloth_reference.BINDING
assert reference.BINDING == step_fem_cloth.CLOTH.binding
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules)
'''


def test_reference_modules_import_without_nki():
    result = subprocess.run([sys.executable, '-B', '-c', _BLOCKED], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cloth_ports_use_the_cloth_step_binding():
    from neuron_sim.cloth.core.cloth_step_entry import reference as cloth_reference
    from neuron_sim.coupling.deformable import step_fem_cloth

    assert step_fem_cloth.CLOTH.local == cloth_reference.BINDING
    assert step_fem_cloth.CLOTH.binding.segment == 'fem_cloth_advance'


@pytest.mark.simulator
def test_reference_binding_matches_the_kernel_binding():
    from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_kernel
    from neuron_sim.coupling.deformable import step_fem_cloth

    assert step_fem_cloth.CLOTH.local == cloth_kernel.BINDING
