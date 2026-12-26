"""The exception hierarchy of neuron_sim and the helpers that build unknown-name messages."""

import pytest

from neuron_sim import errors
from neuron_sim.errors import (
    CameraError,
    ControlError,
    DependencyError,
    DeviceError,
    Error,
    FieldError,
    InvalidArgumentError,
    InvalidTypeError,
    NotAttachedError,
    NotBuiltError,
    OptionsError,
    OutOfRangeError,
    SceneError,
    SettingError,
    ShapeError,
    StateError,
    UnknownNameError,
    UnsupportedModelError,
    UnsupportedSettingError,
    close_matches,
    options_label,
    unknown,
)

HIERARCHY = [
    (InvalidArgumentError, ValueError),
    (InvalidTypeError, TypeError),
    (OutOfRangeError, IndexError),
    (DeviceError, ValueError),
    (FieldError, ValueError),
    (ShapeError, ValueError),
    (OptionsError, ValueError),
    (SceneError, ValueError),
    (ControlError, ValueError),
    (CameraError, ValueError),
    (StateError, ValueError),
    (SettingError, ValueError),
    (UnknownNameError, KeyError),
    (NotAttachedError, KeyError),
    (UnsupportedModelError, NotImplementedError),
    (UnsupportedSettingError, NotImplementedError),
    (NotBuiltError, RuntimeError),
    (DependencyError, ImportError),
]


@pytest.mark.parametrize(("cls", "builtin"), HIERARCHY, ids=lambda value: value.__name__)
def test_every_class_is_an_error_and_its_builtin(cls, builtin):
    assert issubclass(cls, Error)
    assert issubclass(cls, builtin)
    with pytest.raises(builtin):
        raise cls("message")
    with pytest.raises(Error):
        raise cls("message")


@pytest.mark.parametrize("cls", [DeviceError, FieldError, ShapeError, OptionsError, SceneError, ControlError,
                                 CameraError, StateError, SettingError], ids=lambda value: value.__name__)
def test_argument_errors_share_one_base(cls):
    assert issubclass(cls, InvalidArgumentError)


def test_not_attached_is_an_unknown_name():
    assert issubclass(NotAttachedError, UnknownNameError)


def test_setting_error_is_an_argument_error():
    assert issubclass(SettingError, InvalidArgumentError)
    assert issubclass(SettingError, ValueError)
    assert not issubclass(SettingError, NotImplementedError)


def test_unsupported_setting_error_is_not_a_value_error():
    assert issubclass(UnsupportedSettingError, Error)
    assert issubclass(UnsupportedSettingError, NotImplementedError)
    assert not issubclass(UnsupportedSettingError, ValueError)
    assert not issubclass(UnsupportedSettingError, UnsupportedModelError)


def test_setting_errors_keep_their_cause():
    original = ValueError("12288 bytes/partition")
    with pytest.raises(SettingError) as info:
        raise SettingError(f"substeps=2: the fused step cannot run this model: {original}") from original
    assert info.value.__cause__ is original
    assert str(info.value) == "substeps=2: the fused step cannot run this model: 12288 bytes/partition"


def test_module_docstring_tree_names_the_setting_errors():
    lines = errors.__doc__.splitlines()
    names = [line.strip(" │├└─").split(" (")[0] for line in lines if "──" in line]
    assert names.index("SettingError") == names.index("StateError") + 1
    assert names.index("UnsupportedSettingError") == names.index("UnsupportedModelError") + 1
    setting = next(line for line in lines if line.strip(" │├└─").startswith("SettingError"))
    unsupported = next(line for line in lines if line.strip(" │├└─").startswith("UnsupportedSettingError"))
    state = next(line for line in lines if line.strip(" │├└─").startswith("StateError"))
    model = next(line for line in lines if line.strip(" │├└─").startswith("UnsupportedModelError"))
    assert setting.index("SettingError") == state.index("StateError")
    assert unsupported.index("UnsupportedSettingError") == model.index("UnsupportedModelError")
    assert "(NotImplementedError)" in unsupported


def test_every_class_has_a_docstring():
    for cls, _ in [(Error, Exception), *HIERARCHY]:
        assert cls.__doc__ and cls.__doc__.strip(), cls.__name__
    assert errors.__doc__ and "UnknownNameError" in errors.__doc__


def test_all_lists_every_public_name():
    expected = {cls.__name__ for cls, _ in HIERARCHY} | {"Error", "close_matches", "options_label", "unknown"}
    assert set(errors.__all__) == expected
    for name in errors.__all__:
        assert hasattr(errors, name)


def test_unknown_name_error_text_is_not_quoted():
    assert str(UnknownNameError("x")) == "x"
    assert str(NotAttachedError("topic 'render' is not attached")) == "topic 'render' is not attached"
    assert str(UnknownNameError()) == ""


def test_unknown_with_close_matches():
    message = unknown("field", "xpos2", ["xpos", "qvel", "qpos"])
    assert message == "unknown field 'xpos2'; did you mean 'xpos' or 'qpos'? Fields: qpos, qvel, xpos"


def test_unknown_with_one_close_match():
    message = unknown("camera", "frnt", ["front", "side"])
    assert message == "unknown camera 'frnt'; did you mean 'front'? Cameras: front, side"


def test_unknown_without_close_matches():
    message = unknown("camera", "zzz", ["side", "front"])
    assert message == "unknown camera 'zzz'; Cameras: front, side"
    assert "did you mean" not in message


def test_unknown_with_no_choices():
    assert unknown("entity", "arm", []) == "unknown entity 'arm'; there are none"
    assert unknown("entity", "arm", iter(())) == "unknown entity 'arm'; there are none"


def test_unknown_plural_and_duplicates():
    assert unknown("entity", "x", ["b", "a", "a"]).endswith("Entities: a, b")
    assert unknown("state field", "x", ["qpos"]).endswith("State fields: qpos")
    assert unknown("name kind", 3, ["body"]) == "unknown name kind 3; Name kinds: body"


def test_unknown_accepts_generators_and_mappings():
    assert unknown("field", "qps", (name for name in ("qpos", "time"))).startswith(
        "unknown field 'qps'; did you mean 'qpos'?")
    assert unknown("kind", "bod", {"body": 1, "geom": 2}).endswith("Kinds: body, geom")


def test_options_label():
    assert options_label("rigid", "terms") == "rigid Options.terms"
    assert options_label("cable", "parameters") == "cable Options.parameters"


def test_close_matches():
    assert close_matches("qpso", ["time", "qpos", "xpos"])[0] == "qpos"
    assert "time" not in close_matches("qpso", ["time", "qpos", "xpos"])
    assert close_matches("zzz", ["qpos", "time"]) == []
    assert close_matches("qpos", []) == []
    assert len(close_matches("a", ["a", "a1", "a2", "a3"], n=2)) == 2
    assert close_matches(7, ["7", "8x"]) == ["7"]
