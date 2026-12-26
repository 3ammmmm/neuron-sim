"""tools/release_run/junit.py: node ids rebuilt from JUnit attributes, outcomes, phases and file discovery.

Every JUnit file here is a small hand-written string in the shape pytest writes, some with the ``file`` and
``line`` attributes of ``junit_family=xunit1`` and some without.
"""

import dataclasses

import pytest

from tools.release_run import junit

HEADER = '<?xml version="1.0" encoding="utf-8"?>\n'

# A run without the xunit1 attributes: classname, name and time only.
PLAIN = HEADER + """<testsuites><testsuite name="pytest" errors="3" failures="2" skipped="2" tests="9" time="4.5">
<testcase classname="tests.rigid.core.test_joints" name="test_pass" time="0.50" />
<testcase classname="tests.rigid.core.test_joints.TestHinge" name="test_fail[1.5-a::b]" time="1.25">
<failure message="assert 1 == 2">tests/rigid/core/test_joints.py:10: in test_fail
    assert 1 == 2
E   assert 1 == 2</failure></testcase>
<testcase classname="tests.rigid.core.test_joints.TestHinge" name="test_setup" time="0.01">
<error message="failed on setup with &quot;ValueError: bad fixture&quot;">E   ValueError: bad fixture</error>
</testcase>
<testcase classname="tests.rigid.core.test_joints" name="test_teardown_only" time="0.02">
<error message="failed on teardown with &quot;RuntimeError: leak&quot;">E   RuntimeError: leak</error>
</testcase>
<testcase classname="tests.rigid.core.test_joints" name="test_fail_then_teardown" time="0.03">
<failure message="ValueError: first">E   ValueError: first</failure>
<error message="failed on teardown with &quot;RuntimeError: second&quot;">E   RuntimeError: second</error>
</testcase>
<testcase classname="tests.rigid.core.test_joints" name="test_skip" time="0.00">
<skipped type="pytest.skip" message="needs the mesh extra">tests/rigid/core/test_joints.py:30: needs the mesh extra
</skipped>
</testcase>
<testcase classname="tests.rigid.core.test_joints" name="test_known" time="0.04">
<skipped type="pytest.xfail" message="known gap" />
</testcase>
<testcase classname="" name="tests.contact.test_broken" time="0.00">
<error message="collection failure">E   ModuleNotFoundError: No module named 'nki'</error>
</testcase>
<testcase classname="tests.contact.test_pairs" name="test_no_time" />
</testsuite></testsuites>
"""

# A run with the xunit1 attributes, including a test inherited from a helper module in another file.
XUNIT1 = HEADER + """<testsuites><testsuite name="pytest" errors="0" failures="0" skipped="0" tests="3" time="1.0">
<testcase classname="tests.support.scenes.TestScene" name="test_build" file="tests/support/scenes.py" line="12"
          time="0.1" />
<testcase classname="tests.rigid.test_inherit.TestInherit" name="test_base" file="tests/support/base.py"
          line="40" time="0.2" />
<testcase classname="" name="tests.render.test_bad" file="tests/render/test_bad.py" time="0.0">
<error message="collection failure">E   ImportError: cannot import name 'x'</error>
</testcase>
</testsuite></testsuites>
"""


def write(folder, name, text):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def by_name(cases):
    return {case.name: case for case in cases}


def test_public_interface():
    assert junit.OUTCOMES == ("passed", "failed", "error", "skipped", "xfailed")
    fields = [field.name for field in dataclasses.fields(junit.Case)]
    assert fields == ["nodeid", "path", "name", "outcome", "phase", "message", "text", "seconds", "source"]


def test_case_is_frozen():
    case = junit.Case("a.py::t", "a.py", "t", "passed", "call", "", "", 0.0, "x.xml")
    with pytest.raises(dataclasses.FrozenInstanceError):
        case.outcome = "failed"


@pytest.mark.parametrize(
    ("classname", "name", "expected"),
    [
        ("tests.rigid.core.test_x", "test_b", "tests/rigid/core/test_x.py::test_b"),
        ("tests.rigid.core.test_x.TestA", "test_b[1-2]", "tests/rigid/core/test_x.py::TestA::test_b[1-2]"),
        ("tests.rigid.test_x.TestA.TestInner", "test_c", "tests/rigid/test_x.py::TestA::TestInner::test_c"),
        ("tests.rigid.test_x", "test_p[0.5-x.y]", "tests/rigid/test_x.py::test_p[0.5-x.y]"),
        ("tests.rigid.test_x.TestA", "test_p[a::b-1.0]", "tests/rigid/test_x.py::TestA::test_p[a::b-1.0]"),
    ],
)
def test_node_id_without_root(classname, name, expected):
    nodeid, path = junit.node_id(classname, name)
    assert nodeid == expected
    assert path == expected.partition("::")[0]


def test_node_id_uses_the_last_test_part_as_module():
    # Folders whose names start with test_ do not end the module early: the last such part wins.
    nodeid, path = junit.node_id("tests.test_group.test_x.TestA", "test_b")
    assert path == "tests/test_group/test_x.py"
    assert nodeid == "tests/test_group/test_x.py::TestA::test_b"


def test_node_id_without_any_test_part_takes_every_part_as_module():
    nodeid, path = junit.node_id("tests.support.scenes", "check")
    assert (nodeid, path) == ("tests/support/scenes.py::check", "tests/support/scenes.py")


def test_node_id_with_root_takes_the_longest_existing_module(tmp_path):
    write(tmp_path, "tests/test_a.py", "")
    write(tmp_path, "tests/test_a/test_b.py", "")
    write(tmp_path, "tests/pkg/scenarios.py", "")
    nodeid, path = junit.node_id("tests.test_a.test_b.TestC", "test_d", root=tmp_path)
    assert (nodeid, path) == ("tests/test_a/test_b.py::TestC::test_d", "tests/test_a/test_b.py")
    nodeid, path = junit.node_id("tests.pkg.scenarios.TestRun", "test_e", root=tmp_path)
    assert (nodeid, path) == ("tests/pkg/scenarios.py::TestRun::test_e", "tests/pkg/scenarios.py")


def test_node_id_with_root_falls_back_to_the_file_attribute(tmp_path):
    nodeid, path = junit.node_id("tests.support.scenes.TestScene", "test_build", file="tests/support/scenes.py",
                                 root=tmp_path)
    assert (nodeid, path) == ("tests/support/scenes.py::TestScene::test_build", "tests/support/scenes.py")


def test_node_id_ignores_a_file_attribute_that_is_not_a_prefix():
    # An inherited test reports the file of its base class; the node id still belongs to the test module.
    nodeid, path = junit.node_id("tests.rigid.test_inherit.TestInherit", "test_base", file="tests/support/base.py")
    assert (nodeid, path) == ("tests/rigid/test_inherit.py::TestInherit::test_base", "tests/rigid/test_inherit.py")


def test_node_id_of_a_collection_error(tmp_path):
    assert junit.node_id("", "tests.contact.test_broken") == ("tests/contact/test_broken.py",) * 2
    assert junit.node_id("", "tests.render.test_bad", file="tests/render/test_bad.py") == (
        "tests/render/test_bad.py", "tests/render/test_bad.py")
    # A conftest import error is reported for its folder.
    (tmp_path / "tests" / "fem").mkdir(parents=True)
    assert junit.node_id("", "tests.fem", root=tmp_path) == ("tests/fem", "tests/fem")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/rigid/core/test_x.py", "rigid"),
        ("tests/chip/rigid/test_x.py", "chip/rigid"),
        ("tests/chip/test_x.py", "chip"),
        ("tests/test_x.py", "tests"),
        ("tests/contact", "contact"),
        ("", "unknown"),
        ("examples/run.py", "examples"),
        ("test_top.py", "(root)"),
    ],
)
def test_area(path, expected):
    assert junit.area(path) == expected


def test_read_outcomes_and_phases(tmp_path):
    source = write(tmp_path, "cpu.xml", PLAIN)
    cases = junit.read([source])
    assert len(cases) == 9
    assert {case.source for case in cases} == {str(source)}
    named = by_name(cases)

    passed = named["test_pass"]
    assert (passed.outcome, passed.phase, passed.message, passed.text) == ("passed", "call", "", "")
    assert passed.nodeid == "tests/rigid/core/test_joints.py::test_pass"
    assert passed.seconds == pytest.approx(0.5)

    failed = named["test_fail[1.5-a::b]"]
    assert (failed.outcome, failed.phase, failed.message) == ("failed", "call", "assert 1 == 2")
    assert failed.nodeid == "tests/rigid/core/test_joints.py::TestHinge::test_fail[1.5-a::b]"
    assert failed.path == "tests/rigid/core/test_joints.py"
    assert "E   assert 1 == 2" in failed.text

    setup = named["test_setup"]
    assert (setup.outcome, setup.phase, setup.message) == ("error", "setup", "ValueError: bad fixture")

    teardown = named["test_teardown_only"]
    assert (teardown.outcome, teardown.phase, teardown.message) == ("error", "teardown", "RuntimeError: leak")

    both = named["test_fail_then_teardown"]
    assert (both.outcome, both.phase, both.message) == ("failed", "call", "ValueError: first")

    skipped = named["test_skip"]
    assert (skipped.outcome, skipped.message) == ("skipped", "needs the mesh extra")
    assert skipped.text.strip().endswith("needs the mesh extra")

    known = named["test_known"]
    assert (known.outcome, known.message) == ("xfailed", "known gap")

    broken = named["tests.contact.test_broken"]
    assert (broken.outcome, broken.phase) == ("error", "collect")
    assert broken.nodeid == broken.path == "tests/contact/test_broken.py"
    assert "ModuleNotFoundError" in broken.text

    assert named["test_no_time"].seconds == 0.0


def test_setup_error_wins_over_skip(tmp_path):
    text = HEADER + """<testsuite><testcase classname="tests.a.test_b" name="test_c">
<skipped type="pytest.skip" message="later" />
<error message="failed on setup with &quot;OSError: disk&quot;" />
</testcase></testsuite>"""
    (case,) = junit.read(write(tmp_path, "one.xml", text))
    assert (case.outcome, case.phase, case.message) == ("error", "setup", "OSError: disk")


def test_read_with_xunit1_attributes(tmp_path):
    cases = junit.read(write(tmp_path, "x.xml", XUNIT1))
    named = by_name(cases)
    assert named["test_build"].nodeid == "tests/support/scenes.py::TestScene::test_build"
    assert named["test_base"].nodeid == "tests/rigid/test_inherit.py::TestInherit::test_base"
    bad = named["tests.render.test_bad"]
    assert (bad.nodeid, bad.outcome, bad.phase) == ("tests/render/test_bad.py", "error", "collect")


def test_read_with_root(tmp_path):
    root = tmp_path / "repo"
    write(root, "tests/pkg/scenarios.py", "")
    text = HEADER + '<testsuite><testcase classname="tests.pkg.scenarios.TestRun" name="test_e" /></testsuite>'
    (case,) = junit.read(write(tmp_path, "r.xml", text), root=root)
    assert case.nodeid == "tests/pkg/scenarios.py::TestRun::test_e"


def test_files_searches_folders_and_sorts(tmp_path):
    a = write(tmp_path, "junit/b.xml", "<testsuite />")
    b = write(tmp_path, "junit/shards/a.xml", "<testsuite />")
    write(tmp_path, "junit/notes.txt", "not xml")
    given = write(tmp_path, "other/report.junit", "<testsuite />")
    found = junit.files([tmp_path / "junit", given, tmp_path / "missing"])
    assert found == sorted([a, b, given])
    assert junit.files(tmp_path / "junit") == sorted([a, b])
    assert junit.files([]) == []


def test_read_folder_reads_every_file(tmp_path):
    write(tmp_path, "j/1.xml", PLAIN)
    write(tmp_path, "j/2.xml", XUNIT1)
    cases = junit.read([tmp_path / "j"])
    assert len(cases) == 12
    assert [case.source for case in cases][0].endswith("1.xml")


def test_bad_xml_names_the_file(tmp_path):
    bad = write(tmp_path, "broken.xml", "<testsuites><testcase name='x'")
    with pytest.raises(ValueError, match="broken.xml"):
        junit.read([bad])
