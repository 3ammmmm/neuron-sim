"""tools/release_run/triage.py: exception types, frames, causes, tables, chip shards and the command line.

The JUnit files and the chip journal folder are small hand-written fakes in ``tmp_path``.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.release_run import junit, triage

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "release_run" / "triage.py"
SITE = "/opt/venv/lib/python3.12/site-packages"

SECTIONS = [
    "## Totals",
    "## By area",
    "## By exception type",
    "## By first neuron_sim frame",
    "## Most common causes",
    "## Collection errors",
    "## Skip reasons",
    "## Slowest tests",
    "## Crashed chip shards",
]

TRACE = f"""tests/rigid/test_step.py:20: in test_step
    sim.step()
neuron_sim/api/sim.py:88: in step
    self._solver.run()
{SITE}/neuron_sim/rigid/solver.py:140: in run
    raise ValueError("bad shape")
E   ValueError: bad shape (3, 4)
"""

HEADER = '<?xml version="1.0" encoding="utf-8"?>\n'


def case(nodeid="tests/rigid/test_a.py::test_a", outcome="failed", phase="call", message="", text="",
         seconds=0.0):
    return junit.Case(nodeid=nodeid, path=nodeid.partition("::")[0], name=nodeid.rpartition("::")[2],
                      outcome=outcome, phase=phase, message=message, text=text, seconds=seconds, source="x.xml")


def junit_case(classname, name, body="", time="0.1", file=None):
    attrs = f'classname="{classname}" name="{name}" time="{time}"'
    if file:
        attrs += f' file="{file}" line="1"'
    return f"<testcase {attrs}>{body}</testcase>"


def suite(*cases):
    return HEADER + '<testsuites><testsuite name="pytest">' + "".join(cases) + "</testsuite></testsuites>"


def write(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# exception_type ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "text", "expected"),
    [
        ("assert 1 == 2", "", "AssertionError"),
        ("assert x\n +  where x = 0", "", "AssertionError"),
        ("AssertionError", "", "AssertionError"),
        ("ValueError: bad shape", "", "ValueError"),
        ("builtins.KeyError: 'qpos'", "", "KeyError"),
        ("numpy.linalg.LinAlgError: Singular matrix", "", "numpy.linalg.LinAlgError"),
        ("Failed: Timeout >900.0s", "", "Timeout"),
        ("", "+++++ Timeout >7200.0s +++++", "Timeout"),
        ("worker 'gw3' crashed while running 'tests/rigid/test_a.py::test_a'", "", "WorkerCrash"),
        ("[XPASS(strict)] known gap", "", "XPassStrict"),
        ("", "E   TypeError: first\nE   RuntimeError: last\nE   assert 0", "RuntimeError"),
        ("something odd happened", "E   neuron_sim.ops.ToolchainError: missing", "neuron_sim.ops.ToolchainError"),
        ("error: lower case", "E   +  where 1 = f()", "Unknown"),
        ("", "", "Unknown"),
    ],
)
def test_exception_type(message, text, expected):
    assert triage.exception_type(case(message=message, text=text)) == expected


# frames ------------------------------------------------------------------------------------------------------


def test_frames_short_form_and_installed_path():
    assert triage.frames(TRACE) == [
        ("tests/rigid/test_step.py", 20, "test_step"),
        ("neuron_sim/api/sim.py", 88, "step"),
        ("neuron_sim/rigid/solver.py", 140, "run"),
    ]


def test_frames_long_form():
    text = "\n".join([
        "    def test_x():",
        ">       f()",
        "",
        "tests/a/test_x.py:5: ",
        "_ _ _ _ _ _ _ _",
        "/opt/tree/neuron_sim/contact/narrow.py:31: ValueError",
    ])
    assert triage.frames(text) == [("neuron_sim/contact/narrow.py", 31, "ValueError")]


def test_frames_cut_at_the_last_package_folder():
    text = "build/neuron_sim/copy/neuron_sim/render/film.py:7: in tone"
    assert triage.frames(text) == [("neuron_sim/render/film.py", 7, "tone")]
    # A folder whose name only ends with the package name is not the package.
    assert triage.frames("tests/my_neuron_sim/test_x.py:3: in test_x") == [
        ("tests/my_neuron_sim/test_x.py", 3, "test_x")]


def test_first_and_deepest_frame():
    failed = case(text=TRACE)
    assert triage.first_frame(failed) == "neuron_sim/api/sim.py:step"
    assert triage.last_frame(failed) == "neuron_sim/rigid/solver.py:run"
    outside = case(text="tests/a/test_x.py:5: in test_x\nE   assert 0")
    assert triage.first_frame(outside) == "(none)"
    assert triage.last_frame(outside) == "(none)"


# normalise and causes ----------------------------------------------------------------------------------------


def test_normalise():
    assert triage.normalise("ValueError: shape (3, 4) at 0x7f3a2b != 12.5e-3\nsecond line") == (
        "ValueError: shape (N, N) at 0x? != N")
    assert triage.normalise("KeyError: test_b2 missing") == "KeyError: test_b2 missing"
    assert triage.normalise("  a \t  b  ") == "a b"
    quoted = "OSError: '" + "x" * 41 + "' short 'kept'"
    assert triage.normalise(quoted) == "OSError: '...' short 'kept'"
    assert len(triage.normalise("y " * 200)) == 160
    assert triage.normalise("") == ""


def test_causes_use_the_last_e_line_for_collection_failures():
    broken = case(nodeid="tests/contact/test_b.py", outcome="error", phase="collect", message="collection failure",
                  text="E   ImportError: first\nE   ModuleNotFoundError: No module named 'nki'")
    assert triage.causes(broken) == ("ModuleNotFoundError", "(none)", "ModuleNotFoundError: No module named 'nki'")


def test_causes_ranking():
    same = [case(nodeid=f"tests/rigid/test_a.py::test_{index}", message="ValueError: bad shape (3, 4)", text=TRACE)
            for index in range(4)]
    other = case(nodeid="tests/fem/test_b.py::test_b", message="assert 1 == 2")
    report = triage.build([*same, other, case(nodeid="tests/fem/test_c.py::test_c", outcome="passed")])
    first, second = report["causes"]
    assert first == {
        "rank": 1,
        "count": 4,
        "type": "ValueError",
        "frame": "neuron_sim/api/sim.py:step",
        "last_frame": "neuron_sim/rigid/solver.py:run",
        "message": "ValueError: bad shape (N, N)",
        "examples": ["tests/rigid/test_a.py::test_0", "tests/rigid/test_a.py::test_1",
                     "tests/rigid/test_a.py::test_2"],
    }
    assert (second["rank"], second["count"], second["type"], second["frame"]) == (2, 1, "AssertionError", "(none)")
    assert triage.build([*same, other], top=1)["causes"] == [first]


# tables ------------------------------------------------------------------------------------------------------


def test_area_table():
    cases = [
        case(nodeid="tests/rigid/test_a.py::test_1", outcome="passed"),
        case(nodeid="tests/rigid/test_a.py::test_2", outcome="failed"),
        case(nodeid="tests/fem/test_b.py::test_1", outcome="error"),
        case(nodeid="tests/fem/test_b.py::test_2", outcome="failed"),
        case(nodeid="tests/chip/fem/test_c.py::test_1", outcome="skipped"),
        case(nodeid="tests/test_top.py::test_1", outcome="xfailed"),
    ]
    rows = triage.area_table(cases)
    assert [row["area"] for row in rows] == ["fem", "rigid", "chip/fem", "tests"]
    assert rows[0] == {"area": "fem", "tests": 2, "passed": 0, "failed": 1, "error": 1, "skipped": 0, "xfailed": 0}
    assert rows[2]["skipped"] == 1
    assert rows[3]["xfailed"] == 1


def test_exception_and_frame_tables():
    cases = [case(nodeid=f"tests/rigid/test_a.py::test_{index}", message="ValueError: x", text=TRACE)
             for index in range(2)]
    cases.append(case(nodeid="tests/fem/test_b.py::test_b", message="ValueError: y"))
    cases.append(case(nodeid="tests/fem/test_b.py::test_c", message="assert 0"))
    report = triage.build(cases)
    assert report["exceptions"][0] == {"type": "ValueError", "count": 3, "areas": ["rigid", "fem"]}
    assert report["frames"][0] == {"frame": "(none)", "count": 2, "types": ["AssertionError", "ValueError"]}
    assert report["frames"][1] == {"frame": "neuron_sim/api/sim.py:step", "count": 2, "types": ["ValueError"]}


def test_build_skips_slowest_and_collection_errors():
    cases = [
        case(nodeid="tests/a/test_x.py::test_1", outcome="skipped", message="needs 2 devices", seconds=0.0),
        case(nodeid="tests/a/test_x.py::test_2", outcome="skipped", message="needs 8 devices", seconds=0.0),
        case(nodeid="tests/a/test_x.py::test_3", outcome="skipped", message="needs mesh", seconds=0.0),
        case(nodeid="tests/a/test_x.py::test_4", outcome="passed", seconds=9.5),
        case(nodeid="tests/b/test_y.py", outcome="error", phase="collect", message="collection failure",
             text="E   ModuleNotFoundError: No module named 'nki'"),
    ]
    report = triage.build(cases, title="cpu tier", inputs=["cpu.xml"])
    assert report["skips"] == [{"reason": "needs N devices", "count": 2}, {"reason": "needs mesh", "count": 1}]
    assert report["slowest"][0] == {"nodeid": "tests/a/test_x.py::test_4", "seconds": 9.5}
    assert report["collection_errors"] == [{"nodeid": "tests/b/test_y.py", "type": "ModuleNotFoundError",
                                            "message": "ModuleNotFoundError: No module named 'nki'"}]
    assert report["failed_nodes"] == ["tests/b/test_y.py"]
    assert report["totals"]["tests"] == 5
    assert report["totals"]["seconds"] == pytest.approx(9.5)


def test_json_keys():
    report = triage.build([case(outcome="passed")], title="t", inputs=["a.xml"])
    assert set(report) == {"schema", "kind", "title", "inputs", "totals", "areas", "exceptions", "frames", "causes",
                           "collection_errors", "skips", "slowest", "chip_journals", "crashed_shards", "failed_nodes"}
    assert (report["schema"], report["kind"]) == (1, "triage")
    assert set(report["totals"]) == {"tests", "passed", "failed", "error", "skipped", "xfailed", "seconds"}
    assert report["crashed_shards"] == []
    assert report["chip_journals"] is None
    json.dumps(report)


def test_render_has_nine_sections_in_order():
    cases = [case(message="assert 0"), case(nodeid="tests/a/test_b.py::t", outcome="passed")]
    text = triage.render(triage.build(cases, title="cpu tier"))
    assert text.startswith("# cpu tier\n")
    positions = [text.index(heading) for heading in SECTIONS]
    assert positions == sorted(positions)
    assert "No chip journals were given." in text


def test_render_escapes_table_cells():
    text = triage.render(triage.build([case(message="ValueError: a | b")]))
    assert "ValueError: a \\| b" in text


# crashed shards ----------------------------------------------------------------------------------------------


def journal(*events):
    return "".join(json.dumps(event) + "\n" for event in events)


@pytest.fixture
def journals(tmp_path):
    folder = tmp_path / "journals"
    folder.mkdir()
    write(folder, "collect.exit", "1\n")
    write(folder, "collect.jsonl", journal(["collected", ["tests/chip/test_a.py::test_a"]]))
    write(folder, "1.exit", "0\n")
    write(folder, "1.jsonl", journal(["start", "tests/chip/test_a.py::test_a"],
                                     ["end", "tests/chip/test_a.py::test_a"]))
    write(folder, "2.exit", "1\n")
    write(folder, "2.jsonl", journal(
        ["collected", ["tests/chip/test_b.py::test_1", "tests/chip/test_b.py::test_2"]],
        ["start", "tests/chip/test_b.py::test_1"],
        ["report", "tests/chip/test_b.py::test_1", "call", "passed"],
        ["end", "tests/chip/test_b.py::test_1"],
        ["start", "tests/chip/test_b.py::test_2"],
        ["report", "tests/chip/test_b.py::test_2", "setup", "passed"],
    ) + "{not json\n")
    write(folder, "10.exit", "-9\n")
    write(folder, "3.exit", "not a number\n")
    return folder


def test_crashed_shards(journals):
    assert triage.crashed_shards(journals) == [
        {"shard": "2", "exit": 1, "last_started": "tests/chip/test_b.py::test_2"},
        {"shard": "10", "exit": -9, "last_started": None},
    ]


def test_a_shard_with_failing_tests_only_is_not_crashed(journals):
    # pytest returned 1 to the worker: the tests failed, the JUnit file is whole and nothing is left unfinished.
    write(journals, "11.exit", "1\n")
    write(journals, "11.jsonl", journal(["collected", ["tests/chip/test_c.py::test_c"]],
                                        ["start", "tests/chip/test_c.py::test_c"],
                                        ["end", "tests/chip/test_c.py::test_c"], ["finish", 1], ["returned", 1]))
    assert [row["shard"] for row in triage.crashed_shards(journals)] == ["2", "10"]
    assert triage.unfinished_nodes(journals) == {"tests/chip/test_b.py::test_2"}


def test_crashed_shards_of_a_missing_folder(tmp_path):
    assert triage.crashed_shards(tmp_path / "missing") == []


def test_crashed_shards_in_the_report(journals):
    report = triage.build([case(outcome="passed")], chip_journals=journals)
    assert [row["shard"] for row in report["crashed_shards"]] == ["2", "10"]
    text = triage.render(report)
    assert "`tests/chip/test_b.py::test_2`" in text


# command line ------------------------------------------------------------------------------------------------


def test_main_writes_every_output(tmp_path, journals):
    xml = write(tmp_path, "junit/cpu.xml", suite(
        junit_case("tests.rigid.test_a", "test_ok"),
        junit_case("tests.rigid.test_a", "test_bad", '<failure message="assert 0">E   assert 0</failure>'),
        junit_case("tests.rigid.test_a", "test_bad", '<failure message="assert 0">E   assert 0</failure>'),
        junit_case("", "tests.fem.test_b", '<error message="collection failure">E   ImportError: x</error>',
                 file="tests/fem/test_b.py"),
    ))
    out = tmp_path / "out"
    status = triage.main([str(tmp_path / "junit"), "--output", str(out / "t.md"), "--json", str(out / "t.json"),
                          "--failed-list", str(out / "failed.txt"), "--title", "cpu tier", "--top", "5",
                          "--root", str(tmp_path), "--chip-journals", str(journals)])
    assert status == 0
    report = json.loads((out / "t.json").read_text())
    assert report["inputs"] == [str(xml)]
    assert report["totals"]["failed"] == 2
    assert report["totals"]["error"] == 1
    # The test that was running when shard 2 crashed has no JUnit record; the rerun list holds it too.
    assert (out / "failed.txt").read_text() == ("tests/chip/test_b.py::test_2\ntests/fem/test_b.py\n"
                                                "tests/rigid/test_a.py::test_bad\n")
    assert (out / "t.md").read_text().startswith("# cpu tier\n")
    assert len(report["crashed_shards"]) == 2


@pytest.mark.parametrize(
    ("bodies", "expected"),
    [
        (["", ""], 0),
        (["", '<skipped type="pytest.skip" message="later" />'], 1),
        (["", '<skipped type="pytest.xfail" message="known" />'], 1),
        (["", '<failure message="assert 0" />'], 1),
        ([], 1),
    ],
)
def test_require_pass(tmp_path, bodies, expected):
    xml = write(tmp_path, "first.xml", suite(*(junit_case("tests.a.test_b", f"test_{index}", body)
                                               for index, body in enumerate(bodies))))
    args = [str(xml), "--output", str(tmp_path / "t.md"), "--root", str(tmp_path)]
    assert triage.main([*args, "--require-pass"]) == expected
    assert triage.main(args) == 0


def test_main_without_files(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert triage.main([str(tmp_path / "empty"), "--output", str(tmp_path / "t.md")]) == 2
    assert "no JUnit XML file" in capsys.readouterr().err
    assert not (tmp_path / "t.md").exists()


def test_main_with_bad_xml(tmp_path, capsys):
    bad = write(tmp_path, "bad.xml", "<testsuites><testcase")
    assert triage.main([str(bad), "--output", str(tmp_path / "t.md")]) == 2
    assert "bad.xml" in capsys.readouterr().err


def test_main_reads_the_other_files_when_one_is_cut_short(tmp_path, capsys):
    good = write(tmp_path, "junit/1.xml", suite(junit_case("tests.a.test_b", "test_c")))
    bad = write(tmp_path, "junit/2.xml", "<testsuites><testcase")
    out = tmp_path / "t.json"
    assert triage.main([str(tmp_path / "junit"), "--output", str(tmp_path / "t.md"), "--json", str(out),
                        "--root", str(tmp_path)]) == 2
    report = json.loads(out.read_text())
    assert report["totals"]["passed"] == 1
    assert report["inputs"] == [str(good)]
    assert report["unreadable"] == [str(bad)]
    assert "## Unreadable JUnit files" in (tmp_path / "t.md").read_text()
    assert "2.xml" in capsys.readouterr().err


def test_main_reports_crashed_shards_without_any_junit_file(tmp_path, journals):
    out = tmp_path / "t.json"
    assert triage.main([str(journals), "--output", str(tmp_path / "t.md"), "--json", str(out),
                        "--chip-journals", str(journals)]) == 2
    report = json.loads(out.read_text())
    assert report["totals"]["tests"] == 0
    assert [row["shard"] for row in report["crashed_shards"]] == ["2", "10"]
    assert report["failed_nodes"] == ["tests/chip/test_b.py::test_2"]


@pytest.mark.parametrize("module", [False, True], ids=["script", "module"])
def test_runs_as_script_and_as_module(tmp_path, module):
    xml = write(tmp_path, "cpu.xml", suite(junit_case("tests.a.test_b", "test_c")))
    entry = ["-m", "tools.release_run.triage"] if module else [str(SCRIPT)]
    command = [sys.executable, "-B", *entry]
    result = subprocess.run([*command, str(xml), "--output", "-", "--require-pass"], cwd=ROOT, capture_output=True,
                            text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert "## Crashed chip shards" in result.stdout
