"""The chip suite wrapper in tools/release_run/chip_suite.py: journals folder, JUnit files per shard, restore.

``tools.run_chip_suite.run`` or ``tools.run_chip_suite.invoke`` is replaced with a fake in every test, so no
pytest child process starts and no device is needed.
"""

import tempfile
from pathlib import Path

import pytest

from tools import run_chip_suite as suite
from tools.release_run import chip_suite

NODES = ("tests/chip/test_a.py::test_one", "tests/chip/test_a.py::test_two", "tests/chip/test_b.py::test_three")


def session(nodes):
    """The journal events of a shard in which every node passed, as ``run_chip_suite.verify`` expects them."""
    events = [["collected", list(nodes)]]
    for node in nodes:
        events.append(["start", node])
        for phase in ("setup", "call", "teardown"):
            events.append(["phase", node, phase, "passed"])
            events.append(["report", node, phase, "passed"])
        events.append(["end", node])
    return [*events, ["finish", 0], ["returned", 0]]


class FakeInvoke:
    """Stands in for ``run_chip_suite.invoke``: records each call and returns a passing journal."""

    def __init__(self):
        self.calls = []

    def __call__(self, root, directory, label, args, marker=""):
        self.calls.append(dict(root=root, directory=directory, label=label, args=list(args), marker=marker))
        if label == "collect":
            return 0, [["collected", list(NODES)], ["finish", 0], ["returned", 0]]
        nodes = [arg for arg in args if "::" in arg]
        return 0, session(nodes)


def assert_restored(fake_invoke):
    assert suite.tempfile is tempfile
    assert suite.invoke is fake_invoke


# ---------------------------------------------------------------------------------------------------------
# junit_invoke


def test_junit_invoke_adds_junitxml_to_shards_but_not_to_collect(tmp_path):
    fake = FakeInvoke()
    wrapper = chip_suite.junit_invoke(fake, tmp_path)
    collect_args = ["--chip", "--collect-only", "tests"]
    assert wrapper("root", tmp_path, "collect", collect_args, "chip")[0] == 0
    shard_args = ["--chip", NODES[2]]
    assert wrapper("root", tmp_path, "2", shard_args) == fake("root", tmp_path, "2", shard_args)
    assert fake.calls[0] == dict(root="root", directory=tmp_path, label="collect", args=collect_args, marker="chip")
    assert fake.calls[1]["args"] == [*shard_args, f"--junitxml={tmp_path / '2.xml'}"]
    assert fake.calls[1]["marker"] == ""
    # The caller's lists are left as they were.
    assert collect_args == ["--chip", "--collect-only", "tests"]
    assert shard_args == ["--chip", NODES[2]]


def test_junit_invoke_puts_the_option_last(tmp_path):
    fake = FakeInvoke()
    chip_suite.junit_invoke(fake, tmp_path)("root", tmp_path, "7", ["--junitxml=other.xml", NODES[0]])
    assert fake.calls[0]["args"][-1] == f"--junitxml={tmp_path / '7.xml'}"


# ---------------------------------------------------------------------------------------------------------
# run, with the real run_chip_suite.run driving a fake invoke


def test_run_uses_the_given_folder_and_writes_one_junit_file_per_shard(tmp_path, monkeypatch):
    fake = FakeInvoke()
    monkeypatch.setattr(suite, "invoke", fake)
    journals = tmp_path / "chip" / "journals"
    assert chip_suite.run(tmp_path, journals, ["-ra"]) == 0
    assert journals.is_dir()
    assert [call["label"] for call in fake.calls] == ["collect", "1", "2"]
    assert {call["directory"] for call in fake.calls} == {journals}
    assert {call["root"] for call in fake.calls} == {tmp_path}
    collect, first, second = fake.calls
    assert not any(arg.startswith("--junitxml") for arg in collect["args"])
    assert collect["marker"] == suite.MARKER
    assert first["args"] == ["--chip", "-ra", NODES[0], NODES[1], f"--junitxml={journals / '1.xml'}"]
    assert second["args"] == ["--chip", "-ra", NODES[2], f"--junitxml={journals / '2.xml'}"]
    assert_restored(fake)


def test_run_returns_the_suite_status_when_a_shard_fails(tmp_path, monkeypatch):
    fake = FakeInvoke()

    def failing(root, directory, label, args, marker=""):
        result = fake(root, directory, label, args, marker)
        return (5, []) if label == "2" else result

    monkeypatch.setattr(suite, "invoke", failing)
    assert chip_suite.run(tmp_path, tmp_path / "journals", []) == 5
    assert fake.calls[-1]["args"][-1] == f"--junitxml={tmp_path / 'journals' / '2.xml'}"
    assert_restored(failing)


def test_run_makes_a_relative_folder_absolute(tmp_path, monkeypatch):
    seen = []

    def fake_run(root, args):
        seen.append(suite.tempfile.mkdtemp(prefix="chip-suite-"))
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(suite, "run", fake_run)
    assert chip_suite.run("root", "relative/journals", []) == 0
    expected = Path.cwd() / "relative" / "journals"
    assert seen == [str(expected)]
    assert expected.is_dir()


def test_run_restores_the_attributes_after_success(tmp_path, monkeypatch):
    fake = FakeInvoke()
    monkeypatch.setattr(suite, "invoke", fake)
    seen = {}

    def fake_run(root, args):
        seen.update(root=root, args=args, folder=suite.tempfile.mkdtemp(prefix="chip-suite-"),
                    invoke=suite.invoke)
        return 3

    monkeypatch.setattr(suite, "run", fake_run)
    assert chip_suite.run("root", tmp_path, ["-x"]) == 3
    assert (seen["root"], seen["args"], seen["folder"]) == ("root", ["-x"], str(tmp_path))
    assert seen["invoke"] is not fake
    assert_restored(fake)


def test_run_restores_the_attributes_after_an_exception(tmp_path, monkeypatch):
    fake = FakeInvoke()
    monkeypatch.setattr(suite, "invoke", fake)

    def fake_run(root, args):
        assert suite.tempfile is not tempfile
        assert suite.invoke is not fake
        raise RuntimeError("device lost")

    monkeypatch.setattr(suite, "run", fake_run)
    with pytest.raises(RuntimeError, match="device lost"):
        chip_suite.run("root", tmp_path, [])
    assert_restored(fake)


def test_run_refuses_a_folder_that_is_not_empty(tmp_path, monkeypatch):
    fake = FakeInvoke()
    monkeypatch.setattr(suite, "invoke", fake)
    monkeypatch.setattr(suite, "run", lambda root, args: pytest.fail("the suite must not start"))
    (tmp_path / "collect.log").write_text("old run\n", encoding="utf-8")
    with pytest.raises(chip_suite.FolderError, match="not empty"):
        chip_suite.run("root", tmp_path, [])
    assert_restored(fake)


def test_run_accepts_an_existing_empty_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "run", lambda root, args: 0)
    assert chip_suite.run("root", tmp_path, []) == 0


def test_run_refuses_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "run", lambda root, args: pytest.fail("the suite must not start"))
    path = tmp_path / "journals"
    path.write_text("", encoding="utf-8")
    with pytest.raises(chip_suite.FolderError, match="not a folder"):
        chip_suite.run("root", path, [])


# ---------------------------------------------------------------------------------------------------------
# main


class FakeRun:
    """Stands in for ``run_chip_suite.run``: records each call with the folder it would use; returns ``status``."""

    def __init__(self):
        self.calls = []
        self.status = 0

    def __call__(self, root, args):
        self.calls.append(dict(root=root, args=args, folder=suite.tempfile.mkdtemp(prefix="chip-suite-")))
        return self.status


@pytest.fixture
def recorded(monkeypatch):
    """Replace run_chip_suite.run with a :class:`FakeRun`."""
    fake = FakeRun()
    monkeypatch.setattr(suite, "run", fake)
    return fake


@pytest.mark.parametrize("argv_tail, expected", [
    (["--", "-ra", "--tb=short", "-k", "slow"], ["-ra", "--tb=short", "-k", "slow"]),
    (["-ra", "tests/chip/test_a.py"], ["-ra", "tests/chip/test_a.py"]),
    (["--", "--journals", "x"], ["--journals", "x"]),
    ([], []),
])
def test_main_passes_the_pytest_arguments(tmp_path, recorded, argv_tail, expected):
    journals = tmp_path / "journals"
    assert chip_suite.main(["--journals", str(journals), *argv_tail]) == 0
    assert recorded.calls == [dict(root=chip_suite.ROOT, args=expected, folder=str(journals))]


def test_main_creates_a_missing_folder(tmp_path, recorded):
    journals = tmp_path / "results" / "chip" / "journals"
    assert chip_suite.main(["--journals", str(journals)]) == 0
    assert journals.is_dir()


def test_main_refuses_a_folder_that_is_not_empty(tmp_path, recorded, capsys):
    (tmp_path / "1.log").write_text("old run\n", encoding="utf-8")
    assert chip_suite.main(["--journals", str(tmp_path), "--", "-ra"]) == 2
    assert recorded.calls == []
    assert "not empty" in capsys.readouterr().err


@pytest.mark.parametrize("status, expected", [(0, 0), (1, 1), (5, 5), (-9, 137), (-15, 143)])
def test_main_maps_the_status_like_the_suite(tmp_path, recorded, status, expected):
    recorded.status = status
    assert chip_suite.main(["--journals", str(tmp_path / "journals")]) == expected


def test_main_requires_journals(recorded):
    with pytest.raises(SystemExit) as exit_info:
        chip_suite.main(["--", "-ra"])
    assert exit_info.value.code == 2
    assert recorded.calls == []


def test_main_does_not_take_an_abbreviated_option(tmp_path, recorded):
    with pytest.raises(SystemExit) as exit_info:
        chip_suite.main(["--journ", str(tmp_path)])
    assert exit_info.value.code == 2


def test_exit_status():
    assert [chip_suite.exit_status(value) for value in (0, 2, -1, -11)] == [0, 2, 129, 139]
