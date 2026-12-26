"""The path tracer timing tool: command line, resident choices, sample rate, image names, records and one cpu run.

Most tests pass a fake simulation factory to ``run_one`` and ``main``, so nothing renders. One test renders a
tiny inline scene on the cpu device and checks the report and the image file.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import neuron_sim as ns
from tools.release_run import pathtrace_timing

RUN_KEYS = {"scene", "device", "nenv", "spp", "bounces", "resident", "cameras", "height", "width", "build_s",
            "first_frame_s", "frames", "frame_s", "mean_frame_s", "min_frame_s", "samples_per_s", "finite",
            "mean_linear_radiance", "images", "notes"}
ERROR_KEYS = {"scene", "device", "nenv", "spp", "resident", "error"}

# A plane, a sphere, one light and one 16 x 12 camera.
TINY_XML = """
<mujoco model="tiny">
  <worldbody>
    <light name="sun" pos="0 0 3" dir="0 0 -1" diffuse="1 1 1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="ball" type="sphere" pos="0 0 0.3" size="0.3" rgba="0.9 0.3 0.2 1"/>
    <camera name="front" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9" resolution="16 12"/>
  </worldbody>
</mujoco>
"""


class FakeSim:
    """Stands in for ``ns.Sim``: records how it was built and returns constant images of a fixed shape."""

    built = []

    def __init__(self, source, nenv=1, device="cpu", options=()):
        self.source = source
        self.nenv = nenv
        self.device = device
        self.options = options
        self.forwards = 0
        self.queries = 0
        FakeSim.built.append(self)

    def forward(self):
        self.forwards += 1

    def query(self, name, **fields):
        assert name == "pathtrace" and not fields
        assert self.forwards == 1
        self.queries += 1
        shape = (self.nenv, 2, 3, 4, 3)
        return {"linear": np.full(shape, 0.5, dtype=np.float32), "srgb": np.full(shape, 188, dtype=np.uint8)}


class BrokenSim:
    """A factory that fails while building."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("no device")


@pytest.fixture(autouse=True)
def _clear_fake():
    FakeSim.built.clear()


def test_parser_defaults():
    args = pathtrace_timing.parse_args(["--output", "out.json"])
    assert args.device == "cpu"
    assert args.scene == [str(pathtrace_timing.DEFAULT_SCENE)]
    assert Path(args.scene[0]).name == "pathtrace_room.xml"
    assert Path(args.scene[0]).parent.name == "assets" and Path(args.scene[0]).parents[1].name == "examples"
    assert args.nenv == [1, 8] and args.spp == [1, 4, 16]
    assert args.bounces == 2 and args.resident == "both" and args.frames == 3
    assert args.images is None and args.output == "out.json"


def test_parser_values():
    args = pathtrace_timing.parse_args(["--device", "trainium", "--scene", "a.xml", "--scene", "b.xml", "--nenv",
                                        "2,4", "--spp", "8", "--bounces", "0", "--resident", "on", "--frames", "5",
                                        "--images", "pics", "--output", "r.json"])
    assert args.device == "trainium" and args.scene == ["a.xml", "b.xml"]
    assert args.nenv == [2, 4] and args.spp == [8] and args.bounces == 0
    assert args.resident == "on" and args.frames == 5 and args.images == "pics"


def test_parser_declares_every_option():
    options = {option for action in pathtrace_timing.build_parser()._actions for option in action.option_strings}
    assert {"--device", "--scene", "--nenv", "--spp", "--bounces", "--resident", "--frames", "--images",
            "--output"} <= options


@pytest.mark.parametrize("argv", [
    [],
    ["--output", "r.json", "--device", "gpu"],
    ["--output", "r.json", "--nenv", "0"],
    ["--output", "r.json", "--spp", "1,,4"],
    ["--output", "r.json", "--bounces", "-1"],
    ["--output", "r.json", "--frames", "0"],
    ["--output", "r.json", "--resident", "maybe"],
])
def test_parser_rejects(argv):
    with pytest.raises(SystemExit) as stop:
        pathtrace_timing.parse_args(argv)
    assert stop.value.code == 2


def test_resident_choices():
    assert pathtrace_timing.resident_choices("off", "trainium") == [False]
    assert pathtrace_timing.resident_choices("on", "simulator") == [True]
    assert pathtrace_timing.resident_choices("both", "trainium") == [False, True]
    for text in ("off", "on", "both"):
        assert pathtrace_timing.resident_choices(text, "cpu") == [False]
    with pytest.raises(ValueError, match="resident"):
        pathtrace_timing.resident_choices("sometimes", "trainium")


def test_samples_per_s():
    assert pathtrace_timing.samples_per_s(2, 3, 12, 16, 4, 0.5) == pytest.approx(2 * 3 * 12 * 16 * 4 / 0.5)
    assert pathtrace_timing.samples_per_s(1, 1, 1, 1, 1, 0.0) is None
    assert pathtrace_timing.samples_per_s(1, 1, 1, 1, 1, None) is None
    assert pathtrace_timing.samples_per_s(1, 1, 1, 1, 1, float("nan")) is None


def test_image_name():
    name = pathtrace_timing.image_name("examples/assets/pathtrace_room.xml", "trainium", 8, 16, True, 0)
    assert name == "pathtrace_room-trainium-n8-spp16-on-cam0.png"
    assert pathtrace_timing.image_name(Path("x/room.xml"), "cpu", 1, 1, False, 2) == "room-cpu-n1-spp1-off-cam2.png"


def test_run_one_with_fake(tmp_path):
    record = pathtrace_timing.run_one(FakeSim, "scenes/room.xml", "simulator", 3, 4, 2, True, 2, tmp_path)
    assert set(record) == RUN_KEYS
    (sim,) = FakeSim.built
    assert sim.source == "scenes/room.xml" and sim.nenv == 3 and sim.device == "simulator"
    (options,) = sim.options
    assert isinstance(options, ns.render.Options)
    assert options.pathtrace == ns.render.PathTrace(spp=4, bounces=2, resident=True)
    assert sim.queries == 3
    assert record["scene"] == "room.xml" and record["device"] == "simulator"
    assert (record["nenv"], record["spp"], record["bounces"], record["resident"]) == (3, 4, 2, True)
    assert (record["cameras"], record["height"], record["width"]) == (2, 3, 4)
    assert record["frames"] == 2 and len(record["frame_s"]) == 2
    assert record["build_s"] >= 0 and record["first_frame_s"] >= 0
    assert record["min_frame_s"] <= record["mean_frame_s"]
    assert record["finite"] is True and record["mean_linear_radiance"] == pytest.approx(0.5)
    assert record["notes"] == []
    expected = ["room-simulator-n3-spp4-on-cam0.png", "room-simulator-n3-spp4-on-cam1.png"]
    assert record["images"] == expected
    for name in expected:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")


def test_run_one_forces_resident_off_on_cpu():
    record = pathtrace_timing.run_one(FakeSim, "room.xml", "cpu", 1, 1, 0, True, 1)
    assert record["resident"] is False and record["images"] == []
    assert record["notes"] == [pathtrace_timing.CPU_RESIDENT_NOTE]
    assert FakeSim.built[0].options[0].pathtrace.resident is False


def test_run_one_error_record():
    record = pathtrace_timing.run_one(BrokenSim, "dir/room.xml", "trainium", 8, 16, 2, False, 3)
    assert record == {"scene": "room.xml", "device": "trainium", "nenv": 8, "spp": 16, "resident": False,
                      "error": "RuntimeError: no device"}
    assert set(record) == ERROR_KEYS


def test_run_one_records_bad_settings_as_error():
    record = pathtrace_timing.run_one(FakeSim, "room.xml", "trainium", 1, 0, 2, False, 1)
    assert record["error"].startswith("ValueError")
    assert FakeSim.built == []


def test_main_with_fake_writes_every_run(tmp_path, capsys):
    output = tmp_path / "report.json"
    status = pathtrace_timing.main(["--device", "trainium", "--scene", "a.xml", "--scene", "b.xml", "--nenv", "1,2",
                                    "--spp", "1,4", "--resident", "both", "--frames", "1", "--output", str(output)],
                                   make_sim=FakeSim)
    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report) == {"schema", "kind", "environment", "arguments", "notes", "runs"}
    assert report["schema"] == 1 and report["kind"] == "pathtrace_timing" and report["notes"] == []
    assert report["arguments"]["device"] == "trainium"
    order = [(run["scene"], run["nenv"], run["resident"], run["spp"]) for run in report["runs"]]
    assert order == [(scene, nenv, resident, spp) for scene in ("a.xml", "b.xml") for nenv in (1, 2)
                     for resident in (False, True) for spp in (1, 4)]
    assert all(set(run) == RUN_KEYS for run in report["runs"])
    assert len(capsys.readouterr().out.splitlines()) == len(order)


def test_main_cpu_notes_and_failure_status(tmp_path):
    output = tmp_path / "report.json"
    status = pathtrace_timing.main(["--scene", "a.xml", "--nenv", "1", "--spp", "1,2", "--output", str(output)],
                                   make_sim=BrokenSim)
    assert status == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(report["runs"]) == 2 and all(set(run) == ERROR_KEYS for run in report["runs"])
    assert report["notes"] == [f"--resident both: {pathtrace_timing.CPU_RESIDENT_NOTE}"]


def test_cpu_run_on_tiny_scene(tmp_path):
    scene = tmp_path / "tiny.xml"
    scene.write_text(TINY_XML, encoding="utf-8")
    images = tmp_path / "images"
    output = tmp_path / "report.json"
    status = pathtrace_timing.main(["--device", "cpu", "--scene", str(scene), "--nenv", "1", "--spp", "1",
                                    "--bounces", "1", "--resident", "off", "--frames", "1", "--images", str(images),
                                    "--output", str(output)])
    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["kind"] == "pathtrace_timing" and report["schema"] == 1
    assert {"utc", "host", "packages"} <= set(report["environment"])
    (run,) = report["runs"]
    assert set(run) == RUN_KEYS
    assert (run["scene"], run["device"], run["nenv"], run["spp"], run["resident"]) == ("tiny.xml", "cpu", 1, 1, False)
    assert (run["cameras"], run["height"], run["width"]) == (1, 12, 16)
    assert run["finite"] is True and run["frames"] == 1
    assert run["samples_per_s"] is not None and run["samples_per_s"] > 0
    assert run["images"] == ["tiny-cpu-n1-spp1-off-cam0.png"]
    pngs = sorted(images.glob("*.png"))
    assert [path.name for path in pngs] == run["images"]
    assert pngs[0].read_bytes().startswith(b"\x89PNG")
