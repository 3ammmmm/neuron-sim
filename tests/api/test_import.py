"""Source-tree imports must work without installing the package or loading physics backends."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "package",
    [
        "neuron_sim",
        "neuron_sim.actuation",
        "neuron_sim.assets",
        "neuron_sim.cable",
        "neuron_sim.cloth",
        "neuron_sim.constraint",
        "neuron_sim.contact",
        "neuron_sim.coupling",
        "neuron_sim.envs",
        "neuron_sim.fem",
        "neuron_sim.io",
        "neuron_sim.mpm",
        "neuron_sim.ops",
        "neuron_sim.pbd",
        "neuron_sim.primitives",
        "neuron_sim.render",
        "neuron_sim.rigid",
        "neuron_sim.runtime",
        "neuron_sim.sensors",
        "neuron_sim.solver",
        "neuron_sim.sph",
    ],
)
def test_source_tree_import(package):
    module = importlib.import_module(package)
    expected = Path(__file__).resolve().parents[2].joinpath(*package.split("."), "__init__.py")
    assert Path(module.__file__).resolve() == expected


def test_version_is_string():
    import neuron_sim

    assert isinstance(neuron_sim.__version__, str)


def test_root_import_is_lightweight(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; import sys; import neuron_sim; print(json.dumps(sorted(sys.modules)))",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    modules = json.loads(result.stdout)
    assert "neuron_sim" in modules
    assert not any(module.split(".")[0] in {"mujoco", "nki", "jax"} for module in modules)
    assert not any(module.startswith("neuron_sim.") for module in modules)
