"""The public surface of the package root: names, lazy loading, version, typing marker and docstrings."""

import ast
import functools
import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import neuron_sim as ns

ROOT_INIT = Path(ns.__file__).resolve()

TOPICS = {
    "rigid",
    "contact",
    "constraint",
    "solver",
    "actuation",
    "mpm",
    "sph",
    "fem",
    "pbd",
    "cloth",
    "cable",
    "coupling",
    "sensors",
    "render",
}

EXPECTED_ALL = {
    "__version__",
    "Sim",
    "Scene",
    "Entity",
    "Camera",
    "State",
    "GymBatch",
    "VideoWriter",
    "preview",
    "write_png",
    "to_rgb8",
    "Error",
    "errors",
    "asset",
    "assets",
    "ops",
    "types",
    "envs",
    "terrain",
    "robotics",
    "load",
    "reset",
    "randomize",
    "usd",
    "DeformableEntity",
    "deformables",
} | TOPICS

# Still reachable as attributes of the package, but not advertised.
UNLISTED = ("runtime", "primitives", "io", "fused", "substeps", "shards", "envs_per_partition", "convergence_exit",
            "balance_engines", "dense_inertia", "matrix_engine_hessian", "JointBackend", "camera")

FRONT_DOOR_CLASSES = ("Sim", "Scene", "Entity", "Camera", "State", "GymBatch")


def _run_python(code, cwd):
    """Run code in a fresh interpreter with this test's import path and return its standard output."""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _public_members(cls):
    """Public methods and properties a class defines or inherits from package classes, first definition wins.

    Returns ``(name, raw member)`` pairs. Members inherited from builtins such as ``object`` or ``tuple`` are
    left out, and so are plain data attributes.
    """
    seen = {}
    for klass in cls.__mro__:
        if not klass.__module__.startswith("neuron_sim"):
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") or name in seen:
                continue
            if isinstance(member, (staticmethod, classmethod)):
                seen[name] = member.__func__
            elif isinstance(member, (property, functools.cached_property)) or inspect.isfunction(member):
                seen[name] = member
    return sorted(seen.items())


def test_all_is_exactly_the_public_set():
    assert len(ns.__all__) == len(set(ns.__all__)), "duplicates in __all__"
    assert set(ns.__all__) == EXPECTED_ALL


def test_dir_lists_all():
    assert dir(ns) == sorted(EXPECTED_ALL)


@pytest.mark.parametrize("name", sorted(ns._LAZY))
def test_every_lazy_name_resolves(name):
    module_name, attribute = ns._LAZY[name]
    value = getattr(ns, name)
    module = importlib.import_module(module_name)
    expected = module if attribute is None else getattr(module, attribute)
    assert value is expected


def test_every_listed_name_is_lazy_or_version():
    assert set(ns.__all__) - {"__version__"} <= set(ns._LAZY)


def test_unknown_attribute_raises_attribute_error():
    name = "not_a_public_name"
    with pytest.raises(AttributeError, match=f"no attribute '{name}'"):
        getattr(ns, name)


def test_scene_is_the_builder_not_the_envs_view():
    scene_module = importlib.import_module("neuron_sim.scene")
    envs_scene_module = importlib.import_module("neuron_sim.envs.scene")
    assert ns.Scene is scene_module.Scene
    assert ns.Scene is not envs_scene_module.Scene
    assert inspect.isclass(envs_scene_module.Scene)
    assert ns.envs.scene.Scene is envs_scene_module.Scene


def test_error_is_the_package_base_error():
    errors_module = importlib.import_module("neuron_sim.errors")
    assert ns.errors is errors_module
    assert ns.Error is errors_module.Error
    assert issubclass(ns.Error, Exception)


def test_front_door_names_point_at_their_modules():
    assert ns.Entity is importlib.import_module("neuron_sim.entity").Entity
    camera_module = importlib.import_module("neuron_sim.camera")
    assert ns.Camera is camera_module.Camera
    assert ns.VideoWriter is camera_module.VideoWriter
    assert ns.preview is camera_module.preview
    assert callable(ns.preview)
    assert ns.write_png is camera_module.write_png
    assert ns.to_rgb8 is camera_module.to_rgb8
    assert ns.State is importlib.import_module("neuron_sim.state").State
    assert ns.GymBatch is importlib.import_module("neuron_sim.envs.gym_batch").GymBatch
    assert ns.load is importlib.import_module("neuron_sim.state").load
    assert ns.reset is importlib.import_module("neuron_sim.reset")
    assert ns.randomize is importlib.import_module("neuron_sim.randomize")
    assert ns.usd is importlib.import_module("neuron_sim.usd")


def test_camera_module_is_reachable_but_not_listed():
    # Listing the module would give it the API page of the class ns.Camera; its functions are listed instead.
    camera_module = importlib.import_module("neuron_sim.camera")
    assert ns.camera is camera_module
    assert "camera" not in ns.__all__
    assert ns.camera.to_rgb8 is ns.to_rgb8
    assert ns.camera.write_png is ns.write_png
    assert {"to_rgb8", "write_png"} <= set(camera_module.__all__)


def test_package_is_marked_typed():
    assert (Path(ns.__file__).parent / "py.typed").is_file()


def test_wheel_ships_the_typing_marker():
    import tomllib

    pyproject = Path(ns.__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("installed package without the source tree")
    data = tomllib.loads(pyproject.read_text())
    assert "py.typed" in data["tool"]["setuptools"]["package-data"]["neuron_sim"]


@pytest.mark.parametrize("name", UNLISTED)
def test_unlisted_names_still_resolve(name):
    assert name not in ns.__all__
    assert name in ns._LAZY
    assert getattr(ns, name) is not None


def test_version_is_a_string_literal():
    tree = ast.parse(ROOT_INIT.read_text(encoding="utf-8"))
    values = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "__version__"
    ]
    assert len(values) == 1, "__version__ must be assigned exactly once at module level"
    literal = values[0]
    assert isinstance(literal, ast.Constant) and isinstance(literal.value, str)
    assert literal.value == ns.__version__
    parts = literal.value.split(".")
    assert len(parts) == 3 and all(part.isdigit() for part in parts)


def test_type_checking_block_mirrors_the_lazy_table():
    tree = ast.parse(ROOT_INIT.read_text(encoding="utf-8"))
    block = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
    )
    bound = {}
    for node in block.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound[alias.asname or alias.name] = (alias.name, None)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound[alias.asname or alias.name] = (node.module, alias.name)
    assert bound == ns._LAZY


@pytest.mark.parametrize("class_name", FRONT_DOOR_CLASSES)
def test_front_door_classes_are_documented(class_name):
    cls = getattr(ns, class_name)
    assert (cls.__doc__ or "").strip(), f"{class_name} has no docstring"
    members = _public_members(cls)
    assert members, f"{class_name} has no public methods or properties"
    missing = [name for name, member in members if not (getattr(member, "__doc__", None) or "").strip()]
    assert not missing, f"{class_name} members without a docstring: {', '.join(missing)}"


def test_root_import_loads_no_submodule(tmp_path):
    code = "import json, sys; import neuron_sim; print(json.dumps(sorted(sys.modules)))"
    modules = json.loads(_run_python(code, tmp_path))
    assert "neuron_sim" in modules
    assert not any(module.startswith("neuron_sim.") for module in modules)
    assert not any(module.split(".")[0] in {"mujoco", "nki", "jax"} for module in modules)


def test_first_use_of_scene_loads_the_scene_module(tmp_path):
    code = (
        "import json, sys; import neuron_sim; "
        "before = sorted(sys.modules); neuron_sim.Scene; "
        "print(json.dumps({'before': before, 'after': sorted(sys.modules)}))"
    )
    result = json.loads(_run_python(code, tmp_path))
    assert not any(module.startswith("neuron_sim.") for module in result["before"])
    assert "neuron_sim.scene" in result["after"]
